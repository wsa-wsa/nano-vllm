import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from cache_throughput_benchmark import (  # noqa: E402
    CORE_WORKLOADS,
    Workload,
    _prompts,
    _summarize,
)
from tier_throughput_benchmark import (  # noqa: E402
    CORE_WORKLOADS as TIER_WORKLOADS,
    TierWorkload,
    _counter_delta,
    _tokens,
)


class ThroughputBenchmarkTest(unittest.TestCase):

    def test_workload_round_trip_and_fixed_prompts(self):
        workload = Workload.parse("scale:same_wave:1024:8:10:128")
        self.assertEqual(Workload.parse(workload.encode()), workload)
        first = _prompts(workload, 1)
        second = _prompts(workload, 99)
        self.assertEqual(first, second)
        producer, prompts = first
        self.assertIsNone(producer)
        self.assertEqual({len(prompt) for prompt in prompts}, {1025})
        self.assertTrue(all(prompt[:1024] == prompts[0][:1024] for prompt in prompts))

    def test_no_share_and_completed_fixtures(self):
        no_share = Workload("none", "no_share", 256, 4, 0, 1)
        producer, prompts = _prompts(no_share, 0)
        self.assertIsNone(producer)
        self.assertEqual(len({prompt[0] for prompt in prompts}), 4)

        completed = Workload("partial", "completed", 200, 4, 0, 1)
        producer, prompts = _prompts(completed, 0)
        self.assertEqual(len(producer), 200)
        self.assertTrue(all(prompt[:200] == producer for prompt in prompts))

    def test_fanout_inputs_use_stable_verified_suffixes(self):
        small = Workload("fanout4", "same_wave", 1024, 4, 0, 1)
        _, prompts = _prompts(small, 0)
        self.assertEqual([prompt[-1] for prompt in prompts], [100, 101, 100, 101])
        large = Workload("fanout16", "same_wave", 1024, 16, 0, 1)
        _, prompts = _prompts(large, 0)
        self.assertEqual(
            [prompt[-1] for prompt in prompts],
            list(range(100, 108)) * 2,
        )

    def test_summary_computes_request_distributions_and_hit_rate(self):
        samples = []
        for index, query_tokens in enumerate((100, 50)):
            samples.append({
                "request_throughput_req_s": 10 + index * 10,
                "output_throughput_tok_s": 20 + index * 20,
                "prefill_query_tokens": query_tokens,
                "logical_prompt_tokens": 100,
                "gpu_peak_allocated_bytes": 1_000 + index,
                "gpu_peak_delta_bytes": 100 + index,
                "output_sha256": "same",
                "requests": [{
                    "ttft_ms": 2 + index,
                    "e2e_latency_ms": 4 + index,
                    "tpot_ms": 1 + index,
                }],
            })
        summary = _summarize(samples)
        self.assertEqual(summary["request_throughput_req_s"]["p50"], 15)
        self.assertEqual(summary["ttft_ms"]["p50"], 2.5)
        self.assertEqual(summary["prefill_query_tokens"]["median_per_round"], 75)
        self.assertEqual(summary["effective_prefill_token_hit_rate"], 0.25)

    def test_tier_workload_and_counter_delta(self):
        workload = TierWorkload.parse("tier:4096:4:1")
        self.assertEqual(TierWorkload.parse(workload.encode()), workload)
        first = _tokens(workload, 1)
        self.assertEqual(first, _tokens(workload, 2))
        prefix, followers = first
        self.assertEqual(len(prefix), 4096)
        self.assertTrue(all(prompt[:4096] == prefix for prompt in followers))
        self.assertEqual(_counter_delta({"a": 7, "b": 9}, {"a": 2, "b": 4}), {
            "a": 5,
            "b": 5,
        })

    def test_default_matrices_cover_required_dimensions(self):
        self.assertEqual({item.prefix_tokens for item in CORE_WORKLOADS}, {
            200, 256, 1024, 4096,
        })
        self.assertTrue({2, 4, 8, 16}.issubset(
            {item.fanout for item in CORE_WORKLOADS}
        ))
        self.assertEqual({item.arrival_ms for item in CORE_WORKLOADS}, {0, 10, 50})
        self.assertEqual({item.output_tokens for item in CORE_WORKLOADS}, {1, 128})
        self.assertEqual({item.prefix_tokens for item in TIER_WORKLOADS}, {
            256, 1024, 4096,
        })

    def test_committed_raw_reports_are_complete(self):
        reports = (
            ("cache_throughput_rtx4060_20260820.json", 12),
            ("cache_throughput_before_optimization_rtx4060_20260820.json", 5),
            ("cache_throughput_optimized_rtx4060_20260820.json", 12),
            ("tier_throughput_rtx4060_20260820.json", 5),
            ("tier_throughput_before_optimization_long_rtx4060_20260820.json", 1),
            ("tier_throughput_optimized_rtx4060_20260820.json", 5),
            ("tier_throughput_eager_rtx4060_20260820.json", 2),
            ("tier_throughput_eager_single_rtx4060_20260820.json", 1),
        )
        for filename, workload_count in reports:
            with self.subTest(filename=filename):
                payload = json.loads(
                    (BENCHMARKS / "results" / filename).read_text()
                )
                self.assertEqual(payload["schema_version"], 1)
                self.assertTrue(payload["all_outputs_match"])
                self.assertEqual(len(payload["workloads"]), workload_count)
                for result in payload["workloads"].values():
                    modes = (
                        ("upstream", "tree_only", "full")
                        if "upstream" in result
                        else ("adaptive", "forced_restore", "forced_recompute")
                    )
                    for mode in modes:
                        process_order = payload["method"]["process_order"]
                        expected_samples = (
                            process_order.count(mode)
                            * payload["method"]["repeats_per_process"]
                        )
                        self.assertEqual(
                            len(result[mode]["request_throughput_req_s"]["samples"]),
                            expected_samples,
                        )

        comparison = json.loads(
            (
                BENCHMARKS
                / "results"
                / "tier_restore_batch_rtx4060_20260820.json"
            ).read_text()
        )
        self.assertEqual(comparison["schema_version"], 1)
        self.assertTrue(comparison["all_outputs_match"])
        self.assertEqual(len(comparison["workloads"]), 4)
        for result in comparison["workloads"].values():
            self.assertTrue(result["outputs_match"])
            for version in ("baseline", "candidate"):
                expected_samples = (
                    comparison["method"]["process_order"].count(version)
                    * comparison["method"]["repeats_per_process"]
                )
                self.assertEqual(
                    len(result[version]["request_throughput_req_s"]["samples"]),
                    expected_samples,
                )


if __name__ == "__main__":
    unittest.main()
