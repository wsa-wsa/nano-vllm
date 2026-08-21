import unittest

from nanovllm.engine.batch import BatchPhase
from nanovllm.engine.prefix_coalescer import PrefixCoalescer
from nanovllm.engine.sequence import SequenceStatus
from tests.prefix_cache_test_support import (
    active_decode,
    assert_manager_invariants,
    runner_output,
    scheduler,
    sequence,
)


class PrefixSchedulerTests(unittest.TestCase):
    def test_mixed_schedule_failure_rolls_back_registered_decode(self):
        target = scheduler(total=4, prefill=3, max_sequences=2, blocks=16)
        decode = active_decode(target, [1, 2], 3)
        resume = sequence([11, 12, 13])
        resume.append_token(14)
        target.waiting.append(resume)
        original_allocate = target.block_manager.try_allocate

        def fail_resume(seq):
            if seq is resume:
                raise RuntimeError("resume allocation failed")
            return original_allocate(seq)

        target.block_manager.try_allocate = fail_resume
        with self.assertRaisesRegex(RuntimeError, "resume allocation"):
            target.schedule()
        target.block_manager.try_allocate = original_allocate
        self.assertFalse(target._inflight)
        self.assertEqual(decode.num_scheduled_tokens, 0)
        self.assertEqual(resume.block_table, [])
        self.assertTrue(
            assert_manager_invariants(target.block_manager, (decode, resume))
        )

        output = target.schedule()
        self.assertEqual(
            tuple(batch.phase for batch in output.batches),
            (BatchPhase.DECODE, BatchPhase.RESUMED_PREFILL),
        )
        for batch in output.batches:
            target.update_from_output(batch, runner_output(batch))
        self.assertFalse(target._inflight)

    def test_decode_created_resume_is_scheduled_in_same_step(self):
        target = scheduler(total=4, prefill=4, max_sequences=2, blocks=2)
        decode = active_decode(target, [1, 2], 3)
        resumed = sequence([11, 12])
        resumed.append_token(13)
        original_decode = target._schedule_decode
        original_prefill = target._schedule_prefill
        resume_calls = []

        def schedule_decode(token_budget, sequence_budget):
            batch = original_decode(token_budget, sequence_budget)
            target.waiting.append(resumed)
            return batch

        def schedule_prefill(phase, token_budget, sequence_budget):
            resume_calls.append((phase, token_budget, sequence_budget))
            return original_prefill(phase, token_budget, sequence_budget)

        target._schedule_decode = schedule_decode
        target._schedule_prefill = schedule_prefill
        output = target.schedule()
        self.assertEqual(
            tuple(batch.phase for batch in output.batches),
            (BatchPhase.DECODE, BatchPhase.RESUMED_PREFILL),
        )
        self.assertEqual(
            resume_calls,
            [(BatchPhase.RESUMED_PREFILL, 3, 1)],
        )

        for batch in reversed(output.batches):
            target.rollback(batch)
        self.assertFalse(target._inflight)
        self.assertTrue(
            assert_manager_invariants(target.block_manager, (decode, resumed))
        )

    def test_chunked_prefill_commit_accepts_preallocated_tail_page(self):
        target = scheduler(total=4, prefill=4, max_sequences=1, blocks=2)
        seq = sequence(range(8))
        target.add(seq)

        first, = target.schedule().batches
        plan, = first.sequences
        self.assertEqual(len(seq.block_table), 2)
        self.assertEqual(len(plan.block_ids), 1)
        self.assertEqual(target.update_from_output(first, runner_output(first)), [])
        self.assertEqual(seq.num_cached_tokens, 4)

        retry, = target.schedule().batches
        target.rollback(retry)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertTrue(assert_manager_invariants(target.block_manager, (seq,)))

        final, = target.schedule().batches
        final_plan, = final.sequences
        self.assertEqual(final_plan.query_start, 4)
        self.assertEqual(len(final_plan.block_ids), 2)
        self.assertEqual(target.update_from_output(final, runner_output(final)), [])
        self.assertEqual(seq.num_cached_tokens, 8)
        self.assertEqual(seq.completion_token_ids, [50_000])
        self.assertEqual(seq.status, SequenceStatus.RUNNING)
        self.assertTrue(assert_manager_invariants(target.block_manager, (seq,)))

    def test_decode_queue_rotates_and_commits_terminal_sequence(self):
        target = scheduler(total=2, prefill=2, max_sequences=2)
        decodes = [
            active_decode(
                target,
                [10 + index],
                20 + index,
                max_tokens=2 if index == 0 else 8,
            )
            for index in range(3)
        ]
        first = target.schedule()
        first_ids = tuple(plan.seq_id for plan in first.batches[0].sequences)
        for batch in first.batches:
            target.update_from_output(batch, runner_output(batch))
        self.assertTrue(decodes[0].is_finished)
        self.assertEqual(decodes[0].block_table, [])

        second = target.schedule()
        second_ids = tuple(plan.seq_id for plan in second.batches[0].sequences)
        self.assertEqual(first.num_query_tokens, 2)
        self.assertEqual(second.num_query_tokens, 2)
        self.assertIn(decodes[2].seq_id, second_ids)
        self.assertNotEqual(first_ids, second_ids)

    def test_unique_prefix_buckets_respect_admission_budget(self):
        target = scheduler(total=6, prefill=6, max_sequences=2)
        target.prefix_coalescer = PrefixCoalescer(2)
        requests = (
            sequence([1, 11, 21]),
            sequence([2, 12, 22]),
            sequence([3, 13, 23]),
        )
        for request in requests:
            target.add(request)

        batch, = target.schedule().batches
        self.assertEqual(
            tuple(plan.seq_id for plan in batch.sequences),
            tuple(request.seq_id for request in requests[:2]),
        )
        self.assertFalse(requests[2].block_table)
        target.rollback(batch)
        self.assertFalse(target._inflight)
        self.assertTrue(assert_manager_invariants(target.block_manager, requests))

    def test_output_length_gate_controls_prefix_coalescing(self):
        cases = (
            (128, None, 1, "the production default permits profitable long outputs"),
            (1, 1, 1, "boundary remains coalesced"),
            (2, 1, 2, "long outputs bypass coalescing"),
            (2, 0, 1, "zero disables the output-length gate"),
        )
        for max_tokens, output_limit, expected_count, label in cases:
            with self.subTest(label):
                overrides = {}
                if output_limit is not None:
                    overrides["prefix_coalescing_max_output_tokens"] = output_limit
                target = scheduler(
                    total=6,
                    prefill=6,
                    max_sequences=2,
                    prefix_coalescing_min_tokens=2,
                    prefix_coalescing_min_saved_tokens=2,
                    **overrides,
                )
                requests = (
                    sequence([1, 2, 3], max_tokens=max_tokens),
                    sequence([1, 2, 4], max_tokens=max_tokens),
                )
                for request in requests:
                    target.add(request)

                batch, = target.schedule().batches
                self.assertEqual(len(batch.sequences), expected_count)
                target.rollback(batch)
                self.assertTrue(
                    assert_manager_invariants(target.block_manager, requests)
                )

        target = scheduler(
            total=12,
            prefill=12,
            max_sequences=4,
            prefix_coalescing_min_tokens=2,
            prefix_coalescing_max_output_tokens=1,
        )
        long_first = sequence([1, 2, 3], max_tokens=2)
        producer = sequence([1, 2, 4], max_tokens=1)
        follower = sequence([1, 2, 5], max_tokens=1)
        long_last = sequence([1, 2, 6], max_tokens=2)
        requests = (long_first, producer, follower, long_last)
        for request in requests:
            target.add(request)

        batch, = target.schedule().batches
        self.assertEqual(
            tuple(plan.seq_id for plan in batch.sequences),
            (long_first.seq_id, producer.seq_id, long_last.seq_id),
        )
        deferral, = target.prefix_coalescer.deferrals
        self.assertEqual((deferral.follower_id, deferral.producer_id), (follower.seq_id, producer.seq_id))
        target.rollback(batch)
        self.assertTrue(assert_manager_invariants(target.block_manager, requests))


if __name__ == "__main__":
    unittest.main()
