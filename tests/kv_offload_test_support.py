from collections import deque
from types import SimpleNamespace

import torch

from nanovllm.engine.batch import RunnerOutput
from nanovllm.engine.kv_transfer import KVTransferCompletion
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.pinned_kv_pool import PinnedKVPool
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


BLOCK_SIZE = 4
PAGE_SHAPE = (2, 2, BLOCK_SIZE)


def scheduler_config(*, blocks=1, tokens=8, sequences=8):
    return SimpleNamespace(
        max_num_seqs=sequences,
        max_num_batched_tokens=tokens,
        max_num_prefill_tokens=tokens,
        eos=-1,
        kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=blocks,
        prefix_coalescing_min_tokens=0,
        prefix_coalescing_min_saved_tokens=0,
    )


def sequence(tokens, *, seq_id=None):
    Sequence.block_size = BLOCK_SIZE
    item = Sequence(
        list(tokens), SamplingParams(max_tokens=1, ignore_eos=True)
    )
    if seq_id is not None:
        item.seq_id = seq_id
    return item


def pinned_pool(*, slots=1, transfers=1):
    return PinnedKVPool(
        slots,
        PAGE_SHAPE,
        torch.float16,
        max_inflight_transfers=transfers,
    )


def make_scheduler(*, blocks=1, pool=None):
    return PrefixScheduler(
        scheduler_config(blocks=blocks), pinned_kv_pool=pool
    )


def publish_entry_chain(target, tokens=(1, 2, 3, 4), *, seq_id=None):
    manager = target.block_manager
    owner = sequence(tokens, seq_id=seq_id)
    allocated, cow = manager.try_allocate(owner)
    assert allocated and cow is None
    owner.num_scheduled_tokens = len(tokens)
    manager.publish_computed_prefix(owner, len(tokens))
    owner.num_cached_tokens = len(tokens)
    owner.num_scheduled_tokens = 0
    entry_ids, matched = manager._prefix_tree.match_entries(
        tokens, manager.default_namespace, touch=False
    )
    assert matched == len(tokens)
    entries = tuple(manager._prefix_tree.entry(entry_id) for entry_id in entry_ids)
    manager.deallocate(owner)
    assert all(
        manager.blocks[entry.gpu_lease[0]].sequence_ref_count == 0
        for entry in entries
    )
    return owner, entries


def publish_cache_only(target, tokens=(1, 2, 3, 4), *, seq_id=None):
    owner, entries = publish_entry_chain(target, tokens, seq_id=seq_id)
    return owner, entries[-1]


def complete_offload(manager, action, succeeded=True):
    manager.mark_transfer_submitted(action)
    return manager.complete_transfer(
        KVTransferCompletion(
            action,
            succeeded,
            None if succeeded else "fake_copy_failure",
        )
    )


def move_entries_to_cpu(manager, entries):
    actions = []
    for entry in entries:
        action = manager.prepare_offload(entry.entry_id)
        assert action is not None
        assert complete_offload(manager, action)
        manager._detach_gpu_lease(entry.entry_id)
        assert entry.gpu_lease is None and entry.cpu_lease is not None
        actions.append(action)
    return tuple(actions)


def runner_output(batch):
    sequence_ids = (
        batch.sequences[target.sequence_index].sequence_id
        for target in batch.sample_targets
    )
    return RunnerOutput(
        batch.batch_id,
        tuple((sequence_id, 50_000) for sequence_id in sequence_ids),
        tuple(action.transaction_id for action in batch.cow_actions),
    )


class FakeTransferRunner:
    def __init__(self, pool):
        self.pinned_kv_pool = pool
        self.pending = {}
        self.ready = set()
        self.outcomes = deque()
        self.enqueue_error = self.run_error = None
        self.log = []

    def call(self, method_name, *args):
        return getattr(self, method_name)(*args)

    def enqueue_kv_transfer(self, action):
        self.log.append(("enqueue", action.transfer_id))
        if self.enqueue_error is not None:
            error, self.enqueue_error = self.enqueue_error, None
            raise error
        if action.transfer_id in self.pending:
            raise RuntimeError("duplicate fake transfer")
        outcome = self.outcomes.popleft() if self.outcomes else True
        self.pending[action.transfer_id] = action, outcome
        return True

    def poll_kv_transfers(self, wait=False):
        self.log.append(("poll", wait))
        if not self.pending:
            return ()
        transfer_ids = (
            (next(iter(self.pending)),)
            if wait
            else tuple(
                transfer_id
                for transfer_id in self.pending
                if transfer_id in self.ready
            )
        )
        completions = []
        for transfer_id in transfer_ids:
            action, succeeded = self.pending.pop(transfer_id)
            self.ready.discard(transfer_id)
            completions.append(
                KVTransferCompletion(
                    action,
                    succeeded,
                    None if succeeded else "fake_copy_failure",
                )
            )
        return tuple(completions)

    def execute_kv_transfers(self, actions):
        self.log.append(("execute", tuple(action.transfer_id for action in actions)))
        if len(actions) == 1:
            self.enqueue_kv_transfer(actions[0])
            return self.poll_kv_transfers(True)
        if self.enqueue_error is not None:
            error, self.enqueue_error = self.enqueue_error, None
            raise error
        completions = []
        for action in actions:
            succeeded = self.outcomes.popleft() if self.outcomes else True
            completions.append(KVTransferCompletion(
                action,
                succeeded,
                None if succeeded else "fake_copy_failure",
            ))
        return tuple(completions)

    def drain_kv_transfers(self):
        self.log.append(("drain",))
        completions = []
        while self.pending:
            completions.extend(self.poll_kv_transfers(True))
        return tuple(completions)

    def has_pending_kv_transfers(self):
        return bool(self.pending)

    def run_batch(self, batch):
        self.log.append(("run_batch", batch.batch_id))
        if self.run_error is not None:
            error, self.run_error = self.run_error, None
            raise error
        return runner_output(batch)

    def exit(self):
        self.log.append(("exit",))


def make_engine(target, runner):
    engine = LLMEngine.__new__(LLMEngine)
    engine.config = SimpleNamespace(enable_prefix_cache=True)
    engine.scheduler, engine.model_runner, engine.ps = target, runner, []
    return engine


def pressure_engine():
    host = pinned_pool()
    target = make_scheduler(pool=host)
    _, entry = publish_cache_only(target)
    request = sequence((9, 10, 11, 12))
    target.add(request)
    runner = FakeTransferRunner(host)
    return make_engine(target, runner), runner, entry, request


def assert_transfer_idle(test, manager, runner=None):
    test.assertEqual(manager._pending_transfers, {})
    test.assertEqual(manager.pinned_kv_pool.inflight_transfers, 0)
    test.assertTrue(
        all(block.transfer_pin_count == 0 for block in manager.blocks)
    )
    if runner is not None:
        test.assertEqual(runner.pending, {})


def assert_step_progress(test, engine, request):
    outputs, tokens = engine._prefix_step()
    test.assertEqual(outputs, [(request.seq_id, [50_000])])
    test.assertEqual(tokens, BLOCK_SIZE)
