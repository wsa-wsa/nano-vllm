import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.batch import (
    BatchPhase,
    BlockCopy,
    ModelRunnerOutput,
    SampleTarget,
    ScheduledSequence,
    ScheduleBatch,
)
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.utils.context import get_context, reset_context, set_context
from tests.prefix_cache_test_support import BLOCK_SIZE, scheduler, sequence


class ModelRunnerTests(unittest.TestCase):
    def test_async_block_copy_failure_drains_all_enqueued_completions(self):
        log = []

        class Completion:
            def __init__(self, copy_id):
                self.copy_id = copy_id

            def wait(self):
                log.append(f"wait-{self.copy_id}")
                if self.copy_id == 1:
                    raise RuntimeError("async failure")

        def block_copy(copy_id, source, destination):
            return BlockCopy(copy_id, copy_id, 0, source, destination, 2, 1, 1)

        runner = object.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner.kv_cache = torch.zeros(2, 1, 4, BLOCK_SIZE, 1, 1)

        def copy_callback(_cache, item):
            log.append(f"copy-{item.copy_id}")
            return Completion(item.copy_id)

        with self.assertRaisesRegex(RuntimeError, "async failure"):
            runner._copy_blocks(
                (block_copy(1, 0, 1), block_copy(2, 2, 3)),
                copy_callback,
            )
        self.assertEqual(log, ["copy-1", "copy-2", "wait-1", "wait-2"])

    def test_default_block_copy_preserves_source_and_destination_tail(self):
        runner = object.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner.kv_cache = torch.full((2, 3, 2, BLOCK_SIZE, 1, 1), -1.0)
        runner.kv_cache[:, :, 0] = torch.arange(BLOCK_SIZE).reshape(1, 1, -1, 1, 1)
        source = runner.kv_cache[:, :, 0].clone()
        block_copy = BlockCopy(1, 1, 0, 0, 1, 2, 1, 1)

        self.assertEqual(runner._copy_blocks((block_copy,)), (1,))
        torch.testing.assert_close(runner.kv_cache[:, :, 0], source)
        torch.testing.assert_close(runner.kv_cache[:, :, 1, :2], source[:, :, :2])
        self.assertTrue(torch.all(runner.kv_cache[:, :, 1, 2:] == -1))

    def test_prefill_slot_ranges_preserve_physical_mapping(self):
        seq = sequence(range(12))
        seq.block_table[:] = [7, 8, 9]
        contiguous = ScheduledSequence.from_sequence(seq, BLOCK_SIZE, 1, 8)
        self.assertIsInstance(contiguous.slot_mapping, range)
        self.assertEqual(tuple(contiguous.slot_mapping), tuple(range(29, 37)))

        seq.block_table[:] = [2, 7, 8]
        suffix = ScheduledSequence.from_sequence(seq, BLOCK_SIZE, 5, 4)
        self.assertIsInstance(suffix.slot_mapping, range)
        self.assertEqual(tuple(suffix.slot_mapping), tuple(range(29, 33)))
        restored = pickle.loads(pickle.dumps(suffix))
        self.assertIsInstance(restored.slot_mapping, range)
        self.assertEqual(restored.slot_mapping, suffix.slot_mapping)

        seq.block_table[-1] = 9
        scattered = ScheduledSequence.from_sequence(seq, BLOCK_SIZE, 5, 4)
        self.assertIsInstance(scattered.slot_mapping, tuple)
        self.assertEqual(scattered.slot_mapping, (29, 30, 31, 36))
        read_only = ScheduledSequence.from_sequence(seq, BLOCK_SIZE, 5, 4, False)
        self.assertEqual(read_only.slot_mapping, (-1,) * 4)

        seq.block_table[:] = [7, 8]
        with self.assertRaisesRegex(RuntimeError, "every effective KV page"):
            ScheduledSequence.from_sequence(seq, BLOCK_SIZE, 1, 8)

    def test_legacy_prefill_metadata(self):
        first = sequence(range(6))
        first.num_cached_tokens = 2
        first.num_scheduled_tokens = 4
        first.block_table[:] = [7, 2]
        second = sequence([10, 11, 12])
        second.num_scheduled_tokens = 3
        second.block_table[:] = [5]
        runner = object.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner._block_tables_cache = None
        runner._to_cuda = lambda values, dtype: torch.tensor(values, dtype=dtype)
        self.addCleanup(reset_context)

        input_ids, positions = runner.prepare_prefill([first, second])

        self.assertEqual(input_ids.tolist(), [2, 3, 4, 5, 10, 11, 12])
        self.assertEqual(positions.tolist(), [2, 3, 4, 5, 0, 1, 2])
        context = get_context()
        self.assertTrue(context.is_prefill)
        self.assertEqual(context.cu_seqlens_q.tolist(), [0, 4, 7])
        self.assertEqual(context.cu_seqlens_k.tolist(), [0, 6, 9])
        self.assertEqual((context.max_seqlen_q, context.max_seqlen_k), (4, 6))
        self.assertEqual(context.slot_mapping.tolist(), [30, 31, 8, 9, 20, 21, 22])
        self.assertEqual(context.block_tables.tolist(), [[7, 2], [5, -1]])
        self.assertIsNone(context.sample_indices)

    def test_legacy_decode_metadata(self):
        first = sequence(range(6))
        first.block_table[:] = [7, 2]
        second = sequence([10, 11, 12])
        second.block_table[:] = [5]
        runner = object.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner._block_tables_cache = None
        runner._to_cuda = lambda values, dtype: torch.tensor(values, dtype=dtype)
        self.addCleanup(reset_context)

        input_ids, positions = runner.prepare_decode([first, second])

        self.assertEqual(input_ids.tolist(), [5, 12])
        self.assertEqual(positions.tolist(), [5, 2])
        context = get_context()
        self.assertFalse(context.is_prefill)
        self.assertEqual(context.slot_mapping.tolist(), [9, 22])
        self.assertEqual(context.context_lens.tolist(), [6, 3])
        self.assertEqual(context.block_tables.tolist(), [[7, 2], [5, -1]])
        self.assertIsNone(context.sample_indices)

    def test_graph_decode_stages_static_buffers(self):
        seqs = (sequence([1, 2]), sequence(range(5)), sequence([6, 7, 8]))
        seqs[0].block_table[:] = [10]
        seqs[1].block_table[:] = [20, 21]
        seqs[2].block_table[:] = [30]
        plans = tuple(ScheduledSequence.for_decode(seq, BLOCK_SIZE) for seq in seqs)
        batch = ScheduleBatch(1, BatchPhase.DECODE, plans)

        runner = object.__new__(ModelRunner)
        runner.enforce_eager = False
        runner.graph_bs = [1, 2, 4]
        runner._graph_table_key = None
        runner.graph_vars = {
            "input_ids": torch.zeros(4, dtype=torch.int64),
            "positions": torch.zeros(4, dtype=torch.int64),
            "slot_mapping": torch.zeros(4, dtype=torch.int32),
            "context_lens": torch.zeros(4, dtype=torch.int32),
            "block_tables": torch.zeros(4, 4, dtype=torch.int32),
            "outputs": torch.zeros(4, 2),
        }
        runner._upload = lambda target, values: target.copy_(
            torch.tensor(values, dtype=target.dtype)
        )
        self.addCleanup(reset_context)

        input_ids, positions = runner._prepare_decode_batch(batch)
        graph = runner.graph_vars
        self.assertEqual(input_ids.data_ptr(), graph["input_ids"].data_ptr())
        self.assertEqual(positions.data_ptr(), graph["positions"].data_ptr())
        self.assertEqual(input_ids.tolist(), [2, 4, 8])
        self.assertEqual(positions.tolist(), [1, 4, 2])
        self.assertEqual(graph["slot_mapping"].tolist(), [41, 84, 122, -1])
        self.assertEqual(graph["context_lens"].tolist(), [2, 5, 3, 0])
        self.assertEqual(
            graph["block_tables"][:3, :2].tolist(),
            [[10, -1], [20, 21], [30, -1]],
        )
        self.assertIsNone(get_context().sample_indices)

        replayed = []
        runner.graphs = {4: SimpleNamespace(replay=lambda: replayed.append(True))}
        runner.model = SimpleNamespace(compute_logits=lambda outputs: outputs)
        with patch("nanovllm.engine.model_runner.get_context", side_effect=AssertionError):
            logits = runner.run_model(input_ids, positions, False)
        self.assertEqual(tuple(logits.shape), (3, 2))
        self.assertEqual(replayed, [True])

        set_context(
            False,
            slot_mapping=torch.tensor([1, 2, 3]),
            context_lens=torch.tensor([2, 2, 2]),
            block_tables=torch.tensor([[1], [2], [3]]),
        )
        runner.run_model(torch.tensor([8, 9, 10]), torch.tensor([1, 1, 1]), False)
        self.assertIsNone(runner._graph_table_key)

    def test_cuda_metadata_cache_keys_by_content(self):
        runner = object.__new__(ModelRunner)
        runner._block_tables_cache = None
        runner._temperature_cache = None
        uploads = []

        def freeze(values):
            return tuple(
                freeze(value) if isinstance(value, (list, tuple)) else value
                for value in values
            )

        def upload(values, _dtype):
            result = object()
            uploads.append((freeze(values), result))
            return result

        runner._to_cuda = upload
        tables = [[1, 2], [3]]
        first_tables = runner.prepare_block_tables(tables)
        self.assertIs(runner.prepare_block_tables([(1, 2), [3]]), first_tables)
        self.assertIsNot(runner.prepare_block_tables([[1, 9], [3]]), first_tables)

        temperatures = (
            SimpleNamespace(temperature=0.5),
            SimpleNamespace(temperature=1.0),
        )
        first_temperatures = runner.prepare_sample(temperatures)
        self.assertIs(runner.prepare_sample(temperatures), first_temperatures)
        self.assertIsNot(
            runner.prepare_sample((
                SimpleNamespace(temperature=0.5),
                SimpleNamespace(temperature=1.25),
            )),
            first_temperatures,
        )
        self.assertEqual(
            [values for values, _ in uploads],
            [((1, 2), (3, -1)), ((1, 9), (3, -1)), (0.5, 1.0), (0.5, 1.25)],
        )

    def test_execute_model_routes_prefill_and_decode_shapes(self):
        target = scheduler(total=1, prefill=1, max_sequences=1)
        target.add(sequence([7]))
        prefill_batch, = target.schedule().batches
        prefill_runner = object.__new__(ModelRunner)
        prefill_runner.rank = 1
        prefill_calls = []
        prefill_runner._prepare_inputs = lambda batch, *, paged: (
            prefill_calls.append((batch, paged))
            or (torch.tensor([7]), torch.tensor([0]))
        )
        prefill_runner.run_model = lambda _ids, _positions, is_prefill: (
            prefill_calls.append(is_prefill) or torch.empty(1, 1)
        )

        self.assertEqual(
            prefill_runner.execute_model(prefill_batch),
            ModelRunnerOutput(prefill_batch.batch_id, (), ()),
        )
        self.assertEqual(prefill_calls, [(prefill_batch, False), True])
        target.rollback(prefill_batch)

        cached = sequence(range(BLOCK_SIZE + 1))
        cached.num_cached_tokens = BLOCK_SIZE
        cached.num_scheduled_tokens = 1
        cached.block_table[:] = [0, 1]
        cached_plan = ScheduledSequence.from_sequence(
            cached, BLOCK_SIZE, BLOCK_SIZE, 1
        )
        cached_batch = ScheduleBatch(
            2,
            BatchPhase.FRESH_PREFILL,
            (cached_plan,),
            sample_targets=(SampleTarget(0, 0),),
        )
        prefill_calls.clear()
        prefill_runner.execute_model(cached_batch)
        self.assertEqual(prefill_calls, [(cached_batch, True), False])

        seq = sequence([1, 2])
        seq.block_table[:] = [0]
        plan = ScheduledSequence.for_decode(seq, BLOCK_SIZE)
        decode_batch = ScheduleBatch(
            3,
            BatchPhase.DECODE,
            (plan,),
            sample_targets=(SampleTarget(0, 0),),
        )
        decode_runner = object.__new__(ModelRunner)
        decode_runner.rank = 1
        decode_calls = []
        decode_runner._prepare_decode_batch = lambda batch: (
            decode_calls.append(("decode", batch))
            or (torch.tensor([2]), torch.tensor([1]))
        )
        decode_runner._prepare_inputs = lambda *_args, **_kwargs: self.fail(
            "Decode used generic input preparation"
        )
        decode_runner.run_model = lambda _ids, _positions, is_prefill: (
            decode_calls.append(("model", is_prefill)) or torch.empty(1, 1)
        )

        self.assertEqual(
            decode_runner.execute_model(decode_batch),
            ModelRunnerOutput(decode_batch.batch_id, (), ()),
        )
        self.assertEqual(
            decode_calls,
            [("decode", decode_batch), ("model", False)],
        )
        sparse = ScheduleBatch(4, BatchPhase.DECODE, (plan,))
        with self.assertRaisesRegex(RuntimeError, "sample every Sequence"):
            decode_runner.execute_model(sparse)


if __name__ == "__main__":
    unittest.main()
