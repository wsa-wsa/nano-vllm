import pickle
from collections.abc import Iterable

import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.batch import (
    BatchPhase,
    BlockCopy,
    BlockCopyCallback,
    ModelRunnerOutput,
    ScheduleBatch,
)
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(
        self,
        config: Config,
        rank: int,
        event: Event | list[Event],
        copy_callback: BlockCopyCallback | None = None,
    ):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.copy_callback = copy_callback
        self._block_tables_cache = None
        self._temperature_cache = None
        self._graph_table_key = None

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        num_layers = hf_config.num_hidden_layers
        values_per_block = 2 * num_layers * self.block_size
        values_per_block *= num_kv_heads * head_dim
        block_bytes = values_per_block * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        cache_shape = (2, num_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        self.kv_cache = torch.empty(cache_shape)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, tables):
        key = tuple(tuple(table) for table in tables)
        if self._block_tables_cache is not None and self._block_tables_cache[0] == key:
            return self._block_tables_cache[1]
        max_len = max(map(len, key))
        padded = [list(table) + [-1] * (max_len - len(table)) for table in key]
        block_tables = self._to_cuda(padded, torch.int32)
        self._block_tables_cache = key, block_tables
        return block_tables

    @staticmethod
    def _to_cuda(values, dtype):
        return torch.tensor(values, dtype=dtype, pin_memory=True).cuda(non_blocking=True)

    @staticmethod
    def _upload(target, values):
        source = torch.tensor(values, dtype=target.dtype, device="cpu", pin_memory=True)
        target.copy_(source, non_blocking=True)
        return target

    @staticmethod
    def _copy_block(kv_cache: torch.Tensor, action: BlockCopy):
        """Enqueue all-layer K/V COW on PyTorch's current CUDA stream."""

        source = kv_cache[:, :, action.source_block_id, :action.num_tokens]
        destination = kv_cache[:, :, action.destination_block_id, :action.num_tokens]
        destination.copy_(source)

    def _copy_blocks(self, actions: Iterable[BlockCopy], callback: BlockCopyCallback | None = None) -> tuple[int, ...]:
        """Copy COW pages and drain all async completions before return/raise."""

        callback = callback or getattr(self, "copy_callback", None) or self._copy_block
        actions = tuple(actions)
        num_blocks = self.kv_cache.size(2)
        cache_block_size = self.kv_cache.size(3)
        for action in actions:
            if action.num_tokens >= self.block_size:
                raise ValueError("COW is only valid for a partial block")
            if action.num_tokens > cache_block_size:
                raise ValueError("COW valid token count exceeds the KV layout")
            if not (0 <= action.source_block_id < num_blocks and 0 <= action.destination_block_id < num_blocks):
                raise IndexError("COW block ID is outside the KV cache")

        completions = []
        first_failure: BaseException | None = None
        for action in actions:
            try:
                completion = callback(self.kv_cache, action)
            except BaseException as exc:
                first_failure = exc
                break
            if completion is not None:
                completions.append(completion)
        for completion in completions:
            try:
                wait = getattr(completion, "wait", None)
                if not callable(wait):
                    raise TypeError("COW copy completion must provide wait()")
                wait()
            except BaseException as exc:
                if first_failure is None:
                    first_failure = exc
                else:
                    first_failure.add_note(f"additional COW completion failure while draining: {exc!r}")
        if first_failure is not None:
            raise first_failure
        return tuple(action.copy_id for action in actions)

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slots = []
        for seq in seqs:
            start = seq.num_cached_tokens
            count = seq.num_scheduled_tokens
            end = start + count
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + count)
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            max_seqlen_q = max(max_seqlen_q, count)
            max_seqlen_k = max(max_seqlen_k, end)
            if not seq.block_table:  # warmup runs before KV allocation
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for index in range(start_block, end_block):
                slot_start = seq.block_table[index] * self.block_size
                if index == start_block:
                    slot_start += start % self.block_size
                if index == end_block - 1:
                    slot_end = seq.block_table[index] * self.block_size
                    slot_end += end - index * self.block_size
                else:
                    slot_end = seq.block_table[index] * self.block_size + self.block_size
                slots.extend(range(slot_start, slot_end))

        block_tables = None
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self.prepare_block_tables([seq.block_table for seq in seqs])
        input_ids = self._to_cuda(input_ids, torch.int64)
        positions = self._to_cuda(positions, torch.int64)
        cu_seqlens_q = self._to_cuda(cu_seqlens_q, torch.int32)
        cu_seqlens_k = self._to_cuda(cu_seqlens_k, torch.int32)
        slots = self._to_cuda(slots, torch.int32)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slots,
            None,
            block_tables,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = [seq.last_token for seq in seqs]
        positions = [len(seq) - 1 for seq in seqs]
        slots = [
            seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
            for seq in seqs
        ]
        lengths = [len(seq) for seq in seqs]
        input_ids = self._to_cuda(input_ids, torch.int64)
        positions = self._to_cuda(positions, torch.int64)
        slots = self._to_cuda(slots, torch.int32)
        lengths = self._to_cuda(lengths, torch.int32)
        block_tables = self.prepare_block_tables([seq.block_table for seq in seqs])
        set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=block_tables)
        return input_ids, positions

    def _prepare_inputs(self, batch: ScheduleBatch, *, paged: bool):
        input_ids = []
        positions = []
        slots = []
        block_tables = []
        default_sample_rows = []
        query_row = 0
        for item in batch.sequences:
            query_end = item.query_start + item.query_token_count
            query_tokens = item.sequence[item.query_start:query_end]
            if len(query_tokens) != item.query_token_count:
                raise ValueError("scheduled query span is unavailable on the Sequence")
            input_ids.extend(query_tokens)
            positions.extend(range(item.query_start, query_end))
            slots.extend(item.slot_mapping)
            block_tables.append(item.block_ids)
            if paged:
                default_sample_rows.extend(range(query_row, query_row + item.query_token_count))
            else:
                default_sample_rows.append(query_row + item.query_token_count - 1)
            query_row += item.query_token_count

        input_ids = self._to_cuda(input_ids, torch.int64)
        positions = self._to_cuda(positions, torch.int64)
        slots = self._to_cuda(slots, torch.int32)
        sample_rows = [target.query_row for target in batch.sample_targets]
        samples = None if sample_rows == default_sample_rows else self._to_cuda(sample_rows, torch.int64)
        if paged:
            lengths = self._to_cuda([seq.cached_tokens_after for seq in batch.sequences], torch.int32)
            staged_tables = self.prepare_block_tables(block_tables)
            set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=staged_tables, sample_indices=samples)
            return input_ids, positions

        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        for item in batch.sequences:
            cu_seqlens_q.append(cu_seqlens_q[-1] + item.query_token_count)
            cu_seqlens_k.append(cu_seqlens_k[-1] + item.cached_tokens_after)
        has_paged_context = False
        for item in batch.sequences:
            if item.block_ids and (item.query_start > 0 or not item.write_kv):
                has_paged_context = True
                break
        cu_q = self._to_cuda(cu_seqlens_q, torch.int32)
        cu_k = self._to_cuda(cu_seqlens_k, torch.int32)
        max_q = max(item.query_token_count for item in batch.sequences)
        max_k = max(item.cached_tokens_after for item in batch.sequences)
        staged_tables = self.prepare_block_tables(block_tables) if has_paged_context else None
        set_context(True, cu_q, cu_k, max_q, max_k, slots, None, staged_tables, samples)
        return input_ids, positions

    def _prepare_decode_batch(self, batch: ScheduleBatch):
        """Stage the one-token Decode shape without generic span assembly."""

        sequences = batch.sequences
        tokens = [seq.sequence.last_token for seq in sequences]
        positions = [seq.query_start for seq in sequences]
        slots = [seq.slot_mapping[0] for seq in sequences]
        lengths = [seq.cached_tokens_after for seq in sequences]
        block_tables = [seq.block_ids for seq in sequences]
        max_graph_bs = self.graph_bs[-1] if hasattr(self, "graph_bs") else 0
        if not getattr(self, "enforce_eager", True) and len(sequences) <= max_graph_bs:
            bs = len(sequences)
            graph_bs = next(size for size in self.graph_bs if size >= bs)
            graph = self.graph_vars
            input_ids = self._upload(graph["input_ids"][:bs], tokens)
            positions = self._upload(graph["positions"][:bs], positions)
            slots = self._upload(graph["slot_mapping"][:bs], slots)
            lengths = self._upload(graph["context_lens"][:bs], lengths)
            graph["slot_mapping"][bs:graph_bs].fill_(-1)
            graph["context_lens"][bs:graph_bs].zero_()

            key = tuple(block_tables)
            max_len = max(map(len, key))
            staged_tables = graph["block_tables"][:bs, :max_len]
            if self._graph_table_key != key:
                padded = [list(table) + [-1] * (max_len - len(table)) for table in key]
                self._upload(staged_tables, padded)
                self._graph_table_key = key
            set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=staged_tables)
            return input_ids, positions

        input_ids = self._to_cuda(tokens, torch.int64)
        positions = self._to_cuda(positions, torch.int64)
        slots = self._to_cuda(slots, torch.int32)
        lengths = self._to_cuda(lengths, torch.int32)
        staged_tables = self.prepare_block_tables(block_tables)
        set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=staged_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        key = tuple(seq.temperature for seq in seqs)
        if self._temperature_cache is not None and self._temperature_cache[0] == key:
            return self._temperature_cache[1]
        temperatures = self._to_cuda(key, torch.float32)
        self._temperature_cache = key, temperatures
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            input_staged = input_ids.data_ptr() == graph_vars["input_ids"].data_ptr()
            positions_staged = positions.data_ptr() == graph_vars["positions"].data_ptr()
            staged = input_staged and positions_staged
            if not staged:
                context = get_context()
                graph_vars["input_ids"][:bs] = input_ids
                graph_vars["positions"][:bs] = positions
                graph_vars["slot_mapping"].fill_(-1)
                graph_vars["slot_mapping"][:bs] = context.slot_mapping
                graph_vars["context_lens"].zero_()
                graph_vars["context_lens"][:bs] = context.context_lens
                width = context.block_tables.size(1)
                graph_vars["block_tables"][:bs, :width] = context.block_tables
                self._graph_table_key = None
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def execute_model(self, batch: ScheduleBatch, copy_callback: BlockCopyCallback | None = None) -> ModelRunnerOutput:
        """Execute an explicit homogeneous batch without changing Legacy run."""

        try:
            if batch.phase is BatchPhase.DECODE:
                if batch.block_copies:
                    raise RuntimeError("Decode batches cannot carry block copies")
                if not self._is_dense_decode(batch):
                    raise RuntimeError("Decode batches must sample every Sequence in order")
                input_ids, positions = self._prepare_decode_batch(batch)
                sample_seqs = [item.sequence for item in batch.sequences]
                temperatures = self.prepare_sample(sample_seqs) if self.rank == 0 else None
                logits = self.run_model(input_ids, positions, False)
                token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else ()
                samples = tuple(
                    (item.seq_id, int(token_id))
                    for item, token_id in zip(batch.sequences, token_ids)
                )
                return ModelRunnerOutput(batch.batch_id, samples, ())

            completed_copy_ids = self._copy_blocks(batch.block_copies, copy_callback) if batch.block_copies else ()
            single_token = all(item.query_token_count == 1 for item in batch.sequences)
            use_paged_attention = single_token and not self._is_full_prefill(batch)
            input_ids, positions = self._prepare_inputs(batch, paged=use_paged_attention)
            sample_seqs = [batch.sequences[target.sequence_index].sequence for target in batch.sample_targets]
            temperatures = self.prepare_sample(sample_seqs) if self.rank == 0 and sample_seqs else None
            logits = self.run_model(input_ids, positions, batch.is_prefill and not use_paged_attention)
            if self.rank == 0 and batch.sample_targets:
                token_ids = self.sampler(logits, temperatures).tolist()
                samples = tuple(
                    (batch.sequences[target.sequence_index].seq_id, int(token_id))
                    for target, token_id in zip(batch.sample_targets, token_ids)
                )
            else:
                samples = ()
            return ModelRunnerOutput(batch.batch_id, samples, completed_copy_ids)
        finally:
            reset_context()

    @classmethod
    def _is_full_prefill(cls, batch: ScheduleBatch) -> bool:
        if batch.phase is not BatchPhase.FRESH_PREFILL or batch.block_copies:
            return False
        if not cls._samples_all_sequences(batch):
            return False
        for item in batch.sequences:
            if not item.write_kv or item.query_start != item.sequence.num_cached_tokens:
                return False
            if item.query_token_count != item.sequence.num_scheduled_tokens:
                return False
            if item.cached_tokens_after != item.sequence.num_tokens:
                return False
        return True

    @staticmethod
    def _samples_all_sequences(batch: ScheduleBatch) -> bool:
        if len(batch.sample_targets) != len(batch.sequences):
            return False
        for index, target in enumerate(batch.sample_targets):
            if target.sequence_index != index or target.query_row != index:
                return False
        return True

    @classmethod
    def _is_dense_decode(cls, batch: ScheduleBatch) -> bool:
        if batch.phase is not BatchPhase.DECODE:
            return False
        if not cls._samples_all_sequences(batch):
            return False
        for item in batch.sequences:
            if item.query_token_count != 1 or not item.write_kv:
                return False
            if item.query_start != item.sequence.num_tokens - 1:
                return False
            if item.cached_tokens_after != item.sequence.num_tokens:
                return False
        return True

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [size for size in [1, 2, 4, 8] if size <= max_bs]
        self.graph_bs.extend(range(16, max_bs + 1, 16))
        if self.graph_bs[-1] != max_bs:
            self.graph_bs.append(max_bs)
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
            )
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
