from types import SimpleNamespace
import unittest

import torch

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from nanovllm.engine.batch import BatchPhase, COWAction, RunnerOutput
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.prefix_coalescer import PrefixCoalescer, PrefixRequest
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


BLOCK_SIZE = 4


def sequence(tokens, max_tokens=8):
    Sequence.block_size = BLOCK_SIZE
    return Sequence(
        list(tokens), SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    )


def scheduler(total=8, prefill=8, max_sequences=8, blocks=32):
    return PrefixScheduler(SimpleNamespace(
        max_num_seqs=max_sequences,
        max_num_batched_tokens=total,
        max_num_prefill_tokens=prefill,
        eos=-1,
        kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=blocks,
        prefix_coalescing_min_tokens=0,
        prefix_coalescing_min_saved_tokens=0,
    ))


def runner_output(batch):
    sequence_ids = (
        batch.sequences[target.sequence_index].sequence_id
        for target in batch.sample_targets
    )
    return RunnerOutput(
        batch.batch_id,
        tuple((sequence_id, 50_000 + index) for index, sequence_id in enumerate(sequence_ids)),
        tuple(action.transaction_id for action in batch.cow_actions),
    )


def active_decode(target, prompt, completion):
    seq = sequence(prompt)
    cached = target.block_manager.can_allocate(seq)
    assert target.block_manager.allocate(seq, cached) is None
    seq.num_scheduled_tokens = len(prompt)
    target.block_manager.publish_computed_prefix(seq, len(prompt))
    seq.num_cached_tokens = len(prompt)
    seq.num_scheduled_tokens = 0
    seq.append_token(completion)
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    target.running.append(seq)
    return seq


class PrefixCacheRegressionTests(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = BLOCK_SIZE

    def test_saved_work_floor_preserves_small_batch_latency_policy(self):
        def requests(fanout):
            shared = tuple(range(258))
            return tuple(
                PrefixRequest(index, "model", shared + (1000 + index,))
                for index in range(fanout)
            )

        four = PrefixCoalescer(256, min_saved_tokens=1024).plan_admissions(
            requests(4), (), 8
        )
        five = PrefixCoalescer(256, min_saved_tokens=1024).plan_admissions(
            requests(5), (), 8
        )
        self.assertEqual(len(four.admitted), 4)
        self.assertFalse(four.deferrals)
        self.assertEqual(len(five.admitted), 1)
        self.assertEqual(len(five.deferrals), 4)

    def test_deferred_follower_does_not_block_unrelated_admission(self):
        policy = PrefixCoalescer(3)
        producer = PrefixRequest("producer", "model", (1, 2, 3, 4))
        follower = PrefixRequest("follower", "model", (1, 2, 3, 9))
        unrelated = PrefixRequest("unrelated", "model", (7, 8, 9))
        plan = policy.plan_admissions((follower, unrelated), (producer,), 1)
        self.assertEqual(tuple(item.request_id for item in plan.admitted), ("unrelated",))
        self.assertEqual(plan.deferred_ids, {"follower"})

    def test_partial_cow_failure_releases_pin_and_private_page(self):
        manager = PrefixBlockManager(3, BLOCK_SIZE)
        producer = sequence([1, 2, 3])
        self.assertIsNone(manager.allocate(producer, manager.can_allocate(producer)))
        producer.num_scheduled_tokens = 3
        manager.publish_computed_prefix(producer, 3)
        producer.num_cached_tokens = 3
        producer.num_scheduled_tokens = 0
        manager.deallocate(producer)

        follower = sequence([1, 2, 3, 9])
        action = manager.allocate(follower, manager.can_allocate(follower))
        self.assertEqual(manager.block_state(action.source_block_id)["pin_refs"], 1)
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            manager.copy_cow_or_rollback(
                action,
                lambda *_: (_ for _ in ()).throw(RuntimeError("copy failed")),
            )
        self.assertEqual(follower.block_table, [])
        self.assertEqual(manager.block_state(action.source_block_id)["pin_refs"], 0)
        self.assertTrue(manager.check_invariants((follower,)))

    def test_async_cow_failure_drains_all_enqueued_completions(self):
        log = []

        class Completion:
            def __init__(self, transaction_id):
                self.transaction_id = transaction_id

            def wait(self):
                log.append(f"wait-{self.transaction_id}")
                if self.transaction_id == 1:
                    raise RuntimeError("async failure")

        def action(transaction_id, source, destination):
            return COWAction(
                transaction_id, transaction_id, 0, source, destination,
                2, 0, 2, 1, 1,
            )

        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner.kv_cache = torch.zeros(2, 1, 4, BLOCK_SIZE, 1, 1)

        def copy_adapter(_cache, item):
            log.append(f"copy-{item.transaction_id}")
            return Completion(item.transaction_id)

        with self.assertRaisesRegex(RuntimeError, "async failure"):
            runner.execute_cow_actions(
                (action(1, 0, 1), action(2, 2, 3)), copy_adapter
            )
        self.assertEqual(log, ["copy-1", "copy-2", "wait-1", "wait-2"])

    def test_default_cow_copy_preserves_source_and_destination_tail(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner.kv_cache = torch.full((2, 3, 2, BLOCK_SIZE, 1, 1), -1.0)
        runner.kv_cache[:, :, 0] = torch.arange(BLOCK_SIZE).reshape(1, 1, -1, 1, 1)
        source = runner.kv_cache[:, :, 0].clone()
        action = COWAction(1, 1, 0, 0, 1, 2, 0, 2, 1, 1)
        self.assertEqual(runner.execute_cow_actions((action,)), (1,))
        torch.testing.assert_close(runner.kv_cache[:, :, 0], source)
        torch.testing.assert_close(runner.kv_cache[:, :, 1, :2], source[:, :, :2])
        self.assertTrue(torch.all(runner.kv_cache[:, :, 1, 2:] == -1))

    def test_mixed_schedule_failure_rolls_back_registered_decode(self):
        target = scheduler(total=4, prefill=3, max_sequences=2, blocks=16)
        decode = active_decode(target, [1, 2], 3)
        resume = sequence([11, 12, 13])
        resume.append_token(14)
        target.waiting.append(resume)
        original_allocate = target.block_manager.allocate

        def fail_resume(seq, cached):
            if seq is resume:
                raise RuntimeError("resume allocation failed")
            return original_allocate(seq, cached)

        target.block_manager.allocate = fail_resume
        with self.assertRaisesRegex(RuntimeError, "resume allocation"):
            target.schedule()
        target.block_manager.allocate = original_allocate
        self.assertFalse(target._inflight)
        self.assertEqual(decode.num_scheduled_tokens, 0)
        self.assertEqual(resume.block_table, [])
        self.assertTrue(target.block_manager.check_invariants((decode, resume)))

        output = target.schedule()
        self.assertEqual(
            tuple(batch.phase for batch in output.batches),
            (BatchPhase.DECODE, BatchPhase.RESUMED_PREFILL),
        )
        for batch in output.batches:
            target.commit_batch(batch, runner_output(batch))
        self.assertFalse(target._inflight)

    def test_decode_queue_rotates_under_shared_budget(self):
        target = scheduler(total=2, prefill=2, max_sequences=2)
        decodes = [
            active_decode(target, [10 + index], 20 + index)
            for index in range(3)
        ]
        first = target.schedule()
        first_ids = tuple(plan.sequence_id for plan in first.batches[0].sequences)
        for batch in first.batches:
            target.commit_batch(batch, runner_output(batch))
        second = target.schedule()
        second_ids = tuple(plan.sequence_id for plan in second.batches[0].sequences)
        self.assertEqual(first.num_query_tokens, 2)
        self.assertEqual(second.num_query_tokens, 2)
        self.assertIn(decodes[2].seq_id, second_ids)
        self.assertNotEqual(first_ids, second_ids)

    def test_generation_invalidates_evicted_prefix(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        first = sequence([7])
        manager.allocate(first, 0)
        first.num_scheduled_tokens = 1
        manager.publish_computed_prefix(first, 1)
        old_generation = manager.block_state(0)["generation"]
        manager.deallocate(first)
        self.assertEqual(manager.clear_prefix_cache(), 1)

        replacement = sequence([9])
        manager.allocate(replacement, 0)
        self.assertGreater(manager.block_state(0)["generation"], old_generation)
        self.assertEqual(manager.cached_prefix_tokens([7]), 0)
        self.assertTrue(manager.check_invariants((replacement,)))


if __name__ == "__main__":
    unittest.main()
