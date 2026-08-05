import pickle
from types import TracebackType

import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.batch import (
    BatchPhase,
    COWAction,
    KVBlockCopyAdapter,
    RunnerOutput,
    SchedulerBatch,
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
        cow_copy_adapter: KVBlockCopyAdapter | None = None,
    ):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.enable_prefix_cache = config.enable_prefix_cache
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.cow_copy_adapter = cow_copy_adapter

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
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(
        self,
        seqs: list[Sequence],
        context_lens: list[int] | None = None,
    ):
        if context_lens is None:
            valid_tables = [seq.block_table for seq in seqs]
        else:
            valid_tables = [
                seq.block_table[:(context_len + self.block_size - 1) // self.block_size]
                for seq, context_len in zip(seqs, context_lens)
            ]
        return self.stage_block_tables(valid_tables)

    def stage_block_tables(self, valid_tables):
        max_len = max(len(block_table) for block_table in valid_tables)
        block_tables = [
            list(block_table) + [-1] * (max_len - len(block_table))
            for block_table in valid_tables
        ]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    @staticmethod
    def _default_cow_copy(kv_cache: torch.Tensor, action: COWAction):
        """Enqueue all-layer K/V COW on PyTorch's current CUDA stream."""

        kv_cache[
            :, :, action.destination_block_id, :action.valid_tokens
        ].copy_(
            kv_cache[:, :, action.source_block_id, :action.valid_tokens]
        )

    def execute_cow_actions(
        self,
        actions: tuple[COWAction, ...] | list[COWAction],
        copy_adapter: KVBlockCopyAdapter | None = None,
    ) -> tuple[int, ...]:
        """Copy provisional COW pages before their first forward access.

        Default copies are enqueued on the same current stream used by the
        following model forward and therefore require no device synchronize.
        An injected adapter may return a completion object with ``wait()``;
        every such completion is waited before the caller may start forward.
        An adapter that uses another stream must return such a completion and
        report asynchronous failure from ``wait()``; it must not raise after
        enqueueing work whose lifetime cannot otherwise be drained. Any copy
        or wait exception is propagated only after all returned completions
        have been drained, so scheduler rollback cannot recycle pages that an
        earlier asynchronous copy still accesses.
        """

        adapter = (
            copy_adapter
            or getattr(self, "cow_copy_adapter", None)
            or self._default_cow_copy
        )
        actions = tuple(actions)
        num_blocks = self.kv_cache.size(2)
        cache_block_size = self.kv_cache.size(3)
        for action in actions:
            if action.valid_tokens >= self.block_size:
                raise ValueError("COW is only valid for a partial block")
            if action.valid_tokens > cache_block_size:
                raise ValueError("COW valid token count exceeds the KV layout")
            if not (
                0 <= action.source_block_id < num_blocks
                and 0 <= action.destination_block_id < num_blocks
            ):
                raise IndexError("COW block ID is outside the KV cache")

        completions = []
        first_failure: tuple[BaseException, TracebackType | None] | None = None
        for action in actions:
            try:
                completion = adapter(self.kv_cache, action)
            except BaseException as exc:
                first_failure = exc, exc.__traceback__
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
                    first_failure = exc, exc.__traceback__
                else:
                    first_failure[0].add_note(
                        f"additional COW completion failure while draining: {exc!r}"
                    )
        if first_failure is not None:
            error, traceback = first_failure
            raise error.with_traceback(traceback)
        return tuple(action.transaction_id for action in actions)

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        context_lens = []
        has_paged_context = False
        for seq in seqs:
            full_cache_hit = (
                self.enable_prefix_cache
                and seq.num_scheduled_tokens == 0
                and seq.num_cached_tokens == seq.num_tokens
                and bool(seq.block_table)
            )
            if full_cache_hit:
                start = seq.num_tokens - 1
                seqlen_q = 1
                end = seq.num_tokens
            else:
                start = seq.num_cached_tokens
                seqlen_q = seq.num_scheduled_tokens
                end = start + seqlen_q
            seqlen_k = end
            context_lens.append(seqlen_k)
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            if full_cache_hit:
                slot_mapping.append(-1)
                has_paged_context = True
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
            has_paged_context |= seqlen_k > seqlen_q
        if has_paged_context:    # prefix cache
            block_tables = self.prepare_block_tables(
                seqs,
                context_lens if self.enable_prefix_cache else None,
            )
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens_list = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens_list.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(
            seqs,
            context_lens_list if self.enable_prefix_cache else None,
        )
        context_lens = torch.tensor(context_lens_list, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_scheduled_prefill(self, batch: SchedulerBatch):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        valid_tables = []
        for plan in batch.sequences:
            query_end = plan.query_end
            query_tokens = plan.sequence[plan.query_start:query_end]
            if len(query_tokens) != plan.query_token_count:
                raise ValueError("scheduled query span is unavailable on the Sequence")
            input_ids.extend(query_tokens)
            positions.extend(range(plan.query_start, query_end))
            cu_seqlens_q.append(
                cu_seqlens_q[-1] + plan.query_token_count
            )
            cu_seqlens_k.append(cu_seqlens_k[-1] + plan.kv_context_len)
            max_seqlen_q = max(max_seqlen_q, plan.query_token_count)
            max_seqlen_k = max(max_seqlen_k, plan.kv_context_len)
            slot_mapping.extend(plan.slot_mapping)
            valid_tables.append(plan.valid_block_ids)

        input_ids = torch.tensor(
            input_ids, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        positions = torch.tensor(
            positions, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(
            cu_seqlens_q, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(
            cu_seqlens_k, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        sample_indices = torch.tensor(
            [target.query_row for target in batch.sample_targets],
            dtype=torch.int64,
            pin_memory=True,
        ).cuda(non_blocking=True)
        has_paged_context = any(
            plan.query_start > 0
            or plan.kv_context_len > plan.query_token_count
            or not plan.write_kv
            for plan in batch.sequences
        )
        block_tables = (
            self.stage_block_tables(valid_tables)
            if has_paged_context
            else None
        )
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            None,
            block_tables,
            sample_indices,
        )
        return input_ids, positions

    def prepare_scheduled_decode(self, batch: SchedulerBatch):
        """Prepare any homogeneous one-query-token batch for paged attention.

        Besides ordinary Decode batches, a Prefix/COW follower often has only
        its final Prompt token left.  Its attention contract is identical to a
        decode token once the COW actions have materialized the cached prefix:
        store the current K/V, then attend over the complete paged context.
        Keeping the scheduler phase unchanged preserves Prefill accounting and
        commit semantics while avoiding the launch-heavy varlen Prefill path.
        """
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        valid_tables = []
        for plan in batch.sequences:
            query_end = plan.query_end
            query_tokens = plan.sequence[plan.query_start:query_end]
            if len(query_tokens) != 1:
                raise ValueError("decode requires one available query token")
            input_ids.extend(query_tokens)
            positions.append(plan.query_start)
            slot_mapping.extend(plan.slot_mapping)
            context_lens.append(plan.kv_context_len)
            valid_tables.append(plan.valid_block_ids)

        input_ids = torch.tensor(
            input_ids, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        positions = torch.tensor(
            positions, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        context_lens = torch.tensor(
            context_lens, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        sample_indices = torch.tensor(
            [target.query_row for target in batch.sample_targets],
            dtype=torch.int64,
            pin_memory=True,
        ).cuda(non_blocking=True)
        block_tables = self.stage_block_tables(valid_tables)
        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            sample_indices=sample_indices,
        )
        return input_ids, positions

    def prepare_scheduled_sample(self, batch: SchedulerBatch):
        temperatures = [
            batch.sequences[target.sequence_index].sequence.temperature
            for target in batch.sample_targets
        ]
        return torch.tensor(
            temperatures, dtype=torch.float32, pin_memory=True
        ).cuda(non_blocking=True)

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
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
    def run_batch(
        self,
        batch: SchedulerBatch,
        copy_adapter: KVBlockCopyAdapter | None = None,
    ) -> RunnerOutput:
        """Execute an explicit homogeneous batch without changing Legacy run."""

        try:
            if self._can_use_legacy_prefill_fast_path(batch):
                sequences = [plan.sequence for plan in batch.sequences]
                input_ids, positions = self.prepare_prefill(sequences)
                temperatures = (
                    self.prepare_sample(sequences) if self.rank == 0 else None
                )
                logits = self.run_model(input_ids, positions, True)
                token_ids = (
                    self.sampler(logits, temperatures).tolist()
                    if self.rank == 0
                    else ()
                )
                samples = tuple(
                    (plan.sequence_id, int(token_id))
                    for plan, token_id in zip(batch.sequences, token_ids)
                )
                return RunnerOutput(batch.batch_id, samples, ())

            completed_cow_transaction_ids = self.execute_cow_actions(
                batch.cow_actions,
                copy_adapter,
            )
            use_paged_single_query = all(
                plan.query_token_count == 1 for plan in batch.sequences
            )
            if batch.is_prefill and not use_paged_single_query:
                input_ids, positions = self.prepare_scheduled_prefill(batch)
            else:
                input_ids, positions = self.prepare_scheduled_decode(batch)
            temperatures = (
                self.prepare_scheduled_sample(batch)
                if self.rank == 0 and batch.sample_targets
                else None
            )
            logits = self.run_model(
                input_ids,
                positions,
                batch.is_prefill and not use_paged_single_query,
            )
            if self.rank == 0 and batch.sample_targets:
                token_ids = self.sampler(logits, temperatures).tolist()
                samples = tuple(
                    (
                        batch.sequences[target.sequence_index].sequence_id,
                        int(token_id),
                    )
                    for target, token_id in zip(batch.sample_targets, token_ids)
                )
            else:
                samples = ()
            return RunnerOutput(
                batch_id=batch.batch_id,
                samples=samples,
                completed_cow_transaction_ids=completed_cow_transaction_ids,
            )
        finally:
            reset_context()

    @staticmethod
    def _can_use_legacy_prefill_fast_path(batch: SchedulerBatch) -> bool:
        """Recognize the exact full-Prefill subset of the Legacy contract.

        This path is intentionally narrow: no provisional COW, no read-only
        query, no partial chunk, and exactly one final-row sample per request.
        Scheduler commit/rollback remains structured; only host/device staging
        and the already-validated homogeneous Prefill forward are reused.
        """

        if (
            batch.phase is not BatchPhase.FRESH_PREFILL
            or batch.cow_actions
            or len(batch.sample_targets) != len(batch.sequences)
        ):
            return False
        if tuple(
            target.sequence_index for target in batch.sample_targets
        ) != tuple(range(len(batch.sequences))):
            return False
        return all(
            plan.write_kv
            and plan.query_start == plan.sequence.num_cached_tokens
            and plan.query_token_count == plan.sequence.num_scheduled_tokens
            and plan.cached_tokens_after == plan.sequence.num_tokens
            for plan in batch.sequences
        )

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
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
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
