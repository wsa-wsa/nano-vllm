from collections import OrderedDict
from types import SimpleNamespace
import unittest

import torch

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from nanovllm.engine.batch import (
    BatchPhase,
    COWAction,
    RunnerOutput,
    SampleTarget,
    ScheduledSequence,
    SchedulerBatch,
)
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.prefix_coalescer import PrefixCoalescer, PrefixRequest
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context, reset_context
from tests.prefix_cache_test_support import (
    assert_manager_invariants,
    block_state,
    copy_cow_or_rollback,
    prefix_entries,
)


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


def allocate(manager, seq):
    allocated, action = manager.try_allocate(seq)
    assert allocated
    return action


def publish(manager, seq, frontier):
    seq.num_scheduled_tokens = frontier - seq.num_cached_tokens
    manager.publish_computed_prefix(seq, frontier)
    seq.num_cached_tokens = frontier
    seq.num_scheduled_tokens = 0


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
    assert allocate(target.block_manager, seq) is None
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

        four_policy = PrefixCoalescer(256, min_saved_tokens=1024)
        five_policy = PrefixCoalescer(256, min_saved_tokens=1024)
        four = four_policy.plan_admissions(requests(4), (), 8)
        five = five_policy.plan_admissions(requests(5), (), 8)
        self.assertEqual(len(four), 4)
        self.assertFalse(four_policy.deferrals)
        self.assertEqual(len(five), 1)
        self.assertEqual(len(five_policy.deferrals), 4)

    def test_deferred_follower_does_not_block_unrelated_admission(self):
        policy = PrefixCoalescer(3)
        producer = PrefixRequest("producer", "model", (1, 2, 3, 4))
        follower = PrefixRequest("follower", "model", (1, 2, 3, 9))
        unrelated = PrefixRequest("unrelated", "model", (7, 8, 9))
        plan = policy.plan_admissions((follower, unrelated), (producer,), 1)
        self.assertEqual(tuple(item.request_id for item in plan), ("unrelated",))
        self.assertEqual(
            {item.follower_id for item in policy.deferrals}, {"follower"}
        )

    def test_partial_cow_failure_releases_pin_and_private_page(self):
        manager = PrefixBlockManager(3, BLOCK_SIZE)
        producer = sequence([1, 2, 3])
        self.assertIsNone(allocate(manager, producer))
        producer.num_scheduled_tokens = 3
        manager.publish_computed_prefix(producer, 3)
        producer.num_cached_tokens = 3
        producer.num_scheduled_tokens = 0
        manager.deallocate(producer)

        follower = sequence([1, 2, 3, 9])
        action = allocate(manager, follower)
        self.assertEqual(block_state(manager, action.source_block_id)["pin_refs"], 1)
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            copy_cow_or_rollback(
                manager,
                action,
                lambda *_: (_ for _ in ()).throw(RuntimeError("copy failed")),
            )
        self.assertEqual(follower.block_table, [])
        self.assertEqual(block_state(manager, action.source_block_id)["pin_refs"], 0)
        self.assertTrue(assert_manager_invariants(manager, (follower,)))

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
                2, 1, 1,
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
        action = COWAction(1, 1, 0, 0, 1, 2, 1, 1)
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

    def test_decode_commit_does_not_republish_completed_prompt(self):
        target = scheduler()
        seq = active_decode(target, [10, 11], 12)
        seq.max_tokens = 2
        output = target.schedule()
        batch, = output.batches

        def unexpected(*_args, **_kwargs):
            raise AssertionError("Decode touched completed-Prompt metadata")

        target.block_manager.publish_computed_prefix = unexpected
        target.prefix_coalescer.discard = unexpected
        self.assertEqual(target.commit_batch(batch, runner_output(batch)), [seq])
        self.assertTrue(seq.is_finished)

    def test_identity_sample_rows_skip_explicit_gpu_gather(self):
        seq = sequence([1, 2])
        seq.block_table[:] = [0]
        plan = ScheduledSequence.from_sequence(
            seq,
            block_size=BLOCK_SIZE,
            query_start=1,
            query_token_count=1,
        )
        runner = object.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner._to_cuda = lambda values, dtype: torch.tensor(values, dtype=dtype)
        runner.stage_block_tables = lambda tables: torch.tensor(tables)

        identity = SchedulerBatch(
            1,
            BatchPhase.DECODE,
            (plan,),
            sample_targets=(SampleTarget(0, 0),),
        )
        runner._prepare_scheduled(identity, paged=True)
        self.assertIsNone(get_context().sample_indices)

        sparse = SchedulerBatch(2, BatchPhase.DECODE, (plan,))
        runner._prepare_scheduled(sparse, paged=True)
        self.assertEqual(get_context().sample_indices.numel(), 0)
        reset_context()

    def test_tier_logits_hit_skips_readonly_model_and_commits_cow(self):
        seq = sequence([1, 2, 3, 4])
        seq.block_table[:] = [1]
        plan = ScheduledSequence.from_sequence(
            seq,
            block_size=BLOCK_SIZE,
            query_start=3,
            query_token_count=1,
            write_kv=False,
        )
        cow = COWAction(7, seq.seq_id, 0, 0, 1, 3, 1, 1)
        batch = SchedulerBatch(
            9,
            BatchPhase.FRESH_PREFILL,
            (plan,),
            (cow,),
            (SampleTarget(0, 0),),
        )
        runner = ModelRunner.__new__(ModelRunner)
        key = tuple(seq.prompt_token_ids)
        runner._prefix_logits_cache = OrderedDict({
            key: torch.tensor([0.1, 2.0, 0.5])
        })
        runner.kv_cache = torch.empty(0)
        runner.sampler = lambda logits, _temperatures: logits.argmax(dim=-1)
        runner.prepare_scheduled_sample = lambda _batch: torch.ones(1)
        runner.execute_cow_actions = lambda actions, _adapter: tuple(
            action.transaction_id for action in actions
        )
        runner.run_model = lambda *_args: (_ for _ in ()).throw(
            AssertionError("cached Prompt executed a readonly model forward")
        )

        result = runner.run_batch(batch)

        self.assertEqual(result.samples, ((seq.seq_id, 1),))
        self.assertEqual(result.completed_cow_transaction_ids, (7,))

    def test_tier_logits_cache_has_a_hard_lru_bound(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner._prefix_logits_cache = OrderedDict()
        runner._prefix_logits_cache_limit = 2
        seqs = [sequence([index, index + 10]) for index in range(3)]
        for index, seq in enumerate(seqs):
            runner._store_prefix_logits(seq, torch.tensor([float(index)]))
        self.assertEqual(
            tuple(runner._prefix_logits_cache),
            tuple(tuple(seq.prompt_token_ids) for seq in seqs[1:]),
        )

    def test_generation_invalidates_evicted_prefix(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        first = sequence([7])
        allocate(manager, first)
        first.num_scheduled_tokens = 1
        manager.publish_computed_prefix(first, 1)
        old_generation = block_state(manager, 0)["generation"]
        manager.deallocate(first)
        self.assertEqual(manager.clear_prefix_cache(), 1)

        replacement = sequence([9])
        allocate(manager, replacement)
        self.assertGreater(block_state(manager, 0)["generation"], old_generation)
        self.assertEqual(manager.cached_prefix_tokens([7]), 0)
        self.assertTrue(assert_manager_invariants(manager, (replacement,)))

    def test_partial_entry_extends_to_full_and_branches(self):
        manager = PrefixBlockManager(7, BLOCK_SIZE)
        producer = sequence([1, 2, 3, 4])
        allocate(manager, producer)
        source = producer.block_table[0]
        publish(manager, producer, 1)
        publish(manager, producer, 3)
        self.assertEqual(manager.cached_prefix_tokens([1, 2, 3, 8]), 3)
        self.assertEqual(block_state(manager, source)["cache_refs"], 1)

        branch = sequence([1, 2, 9, 10])
        action = allocate(manager, branch)
        self.assertEqual(action.valid_tokens, 2)
        manager.commit_cow(action)
        publish(manager, branch, 4)
        publish(manager, producer, 4)
        self.assertEqual(manager.cached_prefix_tokens(branch.prompt_token_ids), 4)
        self.assertEqual(manager.cached_prefix_tokens(producer.prompt_token_ids), 4)
        self.assertTrue(assert_manager_invariants(manager, (producer, branch)))

    def test_lazy_heap_skips_stale_physical_generation(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        old = sequence([62, 63])
        allocate(manager, old)
        publish(manager, old, 2)
        block_id = old.block_table[0]
        stale_entry = prefix_entries(manager)[0]
        manager.deallocate(old)
        self.assertEqual(manager.clear_prefix_cache(), 1)

        replacement = sequence([64, 65])
        allocate(manager, replacement)
        self.assertEqual(replacement.block_table, [block_id])
        self.assertGreater(
            block_state(manager, block_id)["generation"],
            stale_entry.gpu_lease[1],
        )
        publish(manager, replacement, 2)
        manager.deallocate(replacement)
        manager._prefix_tree._push_eviction_candidate(stale_entry)
        self.assertEqual(manager.evict_cached_blocks_until_free(1), 1)
        self.assertEqual(manager.cached_prefix_tokens(old.prompt_token_ids), 0)
        self.assertEqual(
            manager.cached_prefix_tokens(replacement.prompt_token_ids), 0
        )
        self.assertTrue(assert_manager_invariants(manager, (old, replacement)))

    def test_capacity_eviction_protects_matched_page(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        retained = sequence([71, 72, 73, 74])
        other = sequence([81, 82, 83, 84])
        for item in (retained, other):
            allocate(manager, item)
            publish(manager, item, BLOCK_SIZE)
            manager.deallocate(item)

        follower = sequence([71, 72, 73, 74, 75])
        allocated, action = manager.try_allocate(follower)
        self.assertTrue(allocated)
        self.assertIsNone(action)
        self.assertEqual(follower.num_cached_tokens, BLOCK_SIZE)
        self.assertEqual(
            manager.cached_prefix_tokens(retained.prompt_token_ids), BLOCK_SIZE
        )
        self.assertEqual(manager.cached_prefix_tokens(other.prompt_token_ids), 0)
        self.assertTrue(assert_manager_invariants(manager, (follower,)))

    def test_fresh_admission_skips_impossible_coalescing_probe(self):
        target = scheduler()
        request = sequence([1, 2, 3])
        target.add(request)
        original_match = target.block_manager._prefix_tree.match_entries
        probes = 0

        def counted_match(*args, **kwargs):
            nonlocal probes
            probes += 1
            return original_match(*args, **kwargs)

        target.block_manager._prefix_tree.match_entries = counted_match
        output = target.schedule()
        self.assertEqual(probes, 1)  # only the atomic allocation probe remains
        target.rollback_batch(output.batches[0])
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))

    def test_long_outputs_bypass_inflight_coalescing(self):
        config = SimpleNamespace(
            max_num_seqs=8,
            max_num_batched_tokens=16,
            max_num_prefill_tokens=16,
            eos=-1,
            kvcache_block_size=BLOCK_SIZE,
            num_kvcache_blocks=32,
            prefix_coalescing_min_tokens=2,
            prefix_coalescing_min_saved_tokens=0,
            prefix_coalescing_max_output_tokens=64,
        )
        target = PrefixScheduler(config)
        requests = (sequence([1, 2, 3], 128), sequence([1, 2, 4], 128))
        for request in requests:
            target.add(request)

        output = target.schedule()
        batch, = output.batches
        self.assertEqual(len(batch.sequences), 2)
        self.assertEqual(
            [plan.query_token_count for plan in batch.sequences],
            [3, 3],
        )
        target.rollback_batch(batch)
        self.assertTrue(assert_manager_invariants(target.block_manager, requests))

    def test_leaf_eviction_requeues_touched_parent_without_heap_tie(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        chain = sequence(list(range(2 * BLOCK_SIZE)))
        allocate(manager, chain)
        publish(manager, chain, len(chain))
        manager.deallocate(chain)
        self.assertEqual(
            manager.cached_prefix_tokens(chain.prompt_token_ids, touch=True),
            len(chain),
        )
        self.assertEqual(manager.evict_cached_blocks_until_free(2), 2)
        self.assertEqual(len(manager.free_block_ids), 2)
        self.assertTrue(assert_manager_invariants(manager, (chain,)))


if __name__ == "__main__":
    unittest.main()
