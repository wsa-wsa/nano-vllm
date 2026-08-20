import pickle
from collections import OrderedDict
from dataclasses import dataclass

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
    SampleTarget,
    ScheduledSequence,
    SchedulerBatch,
)
from nanovllm.engine.kv_transfer import (
    KVTransferAction,
    KVTransferCompletion,
    KVTransferKind,
)
from nanovllm.engine.pinned_kv_pool import PinnedKVPool
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


@dataclass(slots=True)
class _PendingKVTransfer:
    action: KVTransferAction
    ready_event: torch.cuda.Event
    completion_event: torch.cuda.Event


class KVTransferQuiescenceError(RuntimeError):
    """The runtime could not prove that an accepted DMA stopped using its pages."""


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
        self.drain_kv_transfers()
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
        self._initialize_kv_transfer_runtime()

    def _initialize_kv_transfer_runtime(self) -> None:
        """Create the optional host slab and its one dedicated copy stream."""

        self.pinned_kv_pool = None
        self._kv_transfer_stream = None
        self._pending_kv_transfers: dict[int, _PendingKVTransfer] = {}
        self._prefix_logits_cache: OrderedDict[
            tuple[int, ...], torch.Tensor
        ] = OrderedDict()
        self._prefix_logits_cache_limit = 0
        capacity = self.config.cpu_kv_cache_bytes
        if not capacity:
            return
        page_shape = tuple(self.kv_cache[:, :, 0].shape)
        pool = PinnedKVPool.from_byte_capacity(
            capacity,
            tuple(page_shape),
            self.kv_cache.dtype,
            max_inflight_transfers=(
                self.config.cpu_kv_cache_max_inflight_transfers
            ),
            max_inflight_bytes=(
                self.config.cpu_kv_cache_max_inflight_bytes
            ),
        )
        stream = torch.cuda.Stream(device=self.kv_cache.device)
        self.pinned_kv_pool = pool
        self._kv_transfer_stream = stream
        self._prefix_logits_cache_limit = pool.num_slots

    @staticmethod
    def _new_kv_transfer_event() -> torch.cuda.Event:
        return torch.cuda.Event()

    def _copy_kv_page(
        self,
        action: KVTransferAction,
        host_page: torch.Tensor,
    ) -> None:
        gpu_page = self.kv_cache[
            :, :, action.gpu_lease[0], :action.valid_tokens
        ]
        host_extent = host_page[:, :, :action.valid_tokens]
        if action.kind is KVTransferKind.D2H:
            host_extent.copy_(gpu_page, non_blocking=True)
        elif action.kind is KVTransferKind.H2D:
            gpu_page.copy_(host_extent, non_blocking=True)
        else:
            raise ValueError("unknown KV transfer kind")

    def enqueue_kv_transfer(self, action: KVTransferAction) -> bool:
        """Enqueue one page copy without publishing either residency."""

        pool = getattr(self, "pinned_kv_pool", None)
        stream = getattr(self, "_kv_transfer_stream", None)
        pending = getattr(self, "_pending_kv_transfers", None)
        if pool is None or stream is None or pending is None:
            return False
        if action.transfer_id in pending:
            raise RuntimeError("KV transfer ID is already pending")
        block_id = action.gpu_lease[0]
        if not 0 <= block_id < self.kv_cache.size(2):
            raise IndexError("KV transfer GPU block is outside the cache")
        if not 0 < action.valid_tokens <= self.kv_cache.size(3):
            raise ValueError("KV transfer valid-token extent is invalid")
        host_page = pool.page(action.cpu_lease)
        expected_shape = tuple(self.kv_cache[:, :, 0].shape)
        if tuple(host_page.shape) != tuple(expected_shape):
            raise RuntimeError("pinned and GPU KV page layouts differ")
        if host_page.dtype != self.kv_cache.dtype:
            raise RuntimeError("pinned and GPU KV page dtypes differ")
        if host_page.device.type != "cpu" or not host_page.is_pinned():
            raise RuntimeError("KV transfer host page must be pinned CPU memory")

        try:
            ready_event = self._new_kv_transfer_event()
            completion_event = self._new_kv_transfer_event()
            producer_stream = torch.cuda.current_stream(self.kv_cache.device)
            ready_event.record(producer_stream)
            stream.wait_event(ready_event)
            with torch.cuda.stream(stream):
                self._copy_kv_page(action, host_page)
                completion_event.record(stream)
            pending[action.transfer_id] = _PendingKVTransfer(
                action,
                ready_event,
                completion_event,
            )
        except BaseException as enqueue_error:
            pending.pop(action.transfer_id, None)
            self._synchronize_kv_transfer_stream("enqueue", enqueue_error)
            raise
        return True

    def _poll_kv_transfer(
        self,
        transfer: _PendingKVTransfer,
        *,
        wait: bool,
    ) -> KVTransferCompletion | None:
        try:
            if wait:
                transfer.completion_event.synchronize()
            elif not transfer.completion_event.query():
                return None
        except BaseException as transfer_error:
            self._synchronize_kv_transfer_stream("completion", transfer_error)
            return KVTransferCompletion(
                transfer.action,
                False,
                type(transfer_error).__name__,
            )
        return KVTransferCompletion(transfer.action, True)

    def _synchronize_kv_transfer_stream(
        self,
        context: str,
        cause: BaseException,
    ) -> None:
        try:
            self._kv_transfer_stream.synchronize()
        except BaseException as synchronize_error:
            fatal_error = KVTransferQuiescenceError(
                "KV copy-stream quiescence could not be confirmed after "
                f"{context} failure"
            )
            add_note = getattr(fatal_error, "add_note", None)
            if callable(add_note):
                add_note(f"original {context} failure: {cause!r}")
            raise fatal_error from synchronize_error

    def poll_kv_transfers(
        self,
        wait: bool = False,
    ) -> tuple[KVTransferCompletion, ...]:
        """Harvest ready copies; optionally wait for the oldest pending copy."""

        pending = getattr(self, "_pending_kv_transfers", None)
        if not pending:
            return ()
        completions: list[KVTransferCompletion] = []
        transfer_ids = tuple(pending)
        for index, transfer_id in enumerate(transfer_ids):
            transfer = pending.get(transfer_id)
            if transfer is None:
                continue
            completion = self._poll_kv_transfer(
                transfer,
                wait=wait and index == 0,
            )
            if completion is None:
                continue
            del pending[transfer_id]
            completions.append(completion)
        return tuple(completions)

    def has_pending_kv_transfers(self) -> bool:
        return bool(getattr(self, "_pending_kv_transfers", None))

    def drain_kv_transfers(self) -> tuple[KVTransferCompletion, ...]:
        """Wait for and consume every accepted page copy."""

        completions: list[KVTransferCompletion] = []
        while getattr(self, "_pending_kv_transfers", None):
            completions.extend(self.poll_kv_transfers(wait=True))
        return tuple(completions)

    def stage_block_tables(self, valid_tables):
        max_len = max(len(block_table) for block_table in valid_tables)
        block_tables = [
            list(block_table) + [-1] * (max_len - len(block_table))
            for block_table in valid_tables
        ]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    @staticmethod
    def _to_cuda(values, dtype):
        return torch.tensor(values, dtype=dtype, pin_memory=True).cuda(
            non_blocking=True
        )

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
        """Copy COW pages and drain all async completions before return/raise."""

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
        first_failure: BaseException | None = None
        for action in actions:
            try:
                completion = adapter(self.kv_cache, action)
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
                    first_failure.add_note(
                        f"additional COW completion failure while draining: {exc!r}"
                    )
        if first_failure is not None:
            raise first_failure
        return tuple(action.transaction_id for action in actions)

    def _legacy_batch(self, seqs: list[Sequence], is_prefill: bool) -> SchedulerBatch:
        """Adapt Legacy sequences to the shared execution snapshot."""

        plans, targets = [], []
        query_row = 0
        for seq in seqs:
            start = seq.num_cached_tokens if is_prefill else len(seq) - 1
            count = seq.num_scheduled_tokens if is_prefill else 1
            if seq.block_table:
                plan = ScheduledSequence.from_sequence(
                    seq,
                    block_size=self.block_size,
                    query_start=start,
                    query_token_count=count,
                )
            else:  # model warmup runs before KV allocation
                plan = ScheduledSequence(
                    seq, start, (), (-1,) * count
                )
            plans.append(plan)
            targets.append(SampleTarget(len(plans) - 1, query_row + count - 1))
            query_row += count
        phase = BatchPhase.FRESH_PREFILL if is_prefill else BatchPhase.DECODE
        return SchedulerBatch(0, phase, tuple(plans), sample_targets=tuple(targets))

    def _prepare_scheduled(self, batch: SchedulerBatch, paged: bool):
        input_ids = []
        positions = []
        slot_mapping = []
        valid_tables = []
        implicit_sample_rows = []
        query_row = 0
        for plan in batch.sequences:
            query_end = plan.query_start + plan.query_token_count
            query_tokens = plan.sequence[plan.query_start:query_end]
            if len(query_tokens) != plan.query_token_count:
                raise ValueError("scheduled query span is unavailable on the Sequence")
            input_ids.extend(query_tokens)
            positions.extend(range(plan.query_start, query_end))
            slot_mapping.extend(plan.slot_mapping)
            valid_tables.append(plan.valid_block_ids)
            if paged:
                implicit_sample_rows.extend(
                    range(query_row, query_row + plan.query_token_count)
                )
            else:
                implicit_sample_rows.append(
                    query_row + plan.query_token_count - 1
                )
            query_row += plan.query_token_count

        input_ids = self._to_cuda(input_ids, torch.int64)
        positions = self._to_cuda(positions, torch.int64)
        slot_mapping = self._to_cuda(slot_mapping, torch.int32)
        sample_rows = [target.query_row for target in batch.sample_targets]
        sample_indices = (
            None
            if sample_rows == implicit_sample_rows
            else self._to_cuda(sample_rows, torch.int64)
        )
        if paged:
            context_lens = self._to_cuda(
                [plan.cached_tokens_after for plan in batch.sequences], torch.int32
            )
            set_context(
                False,
                slot_mapping=slot_mapping,
                context_lens=context_lens,
                block_tables=self.stage_block_tables(valid_tables),
                sample_indices=sample_indices,
            )
            return input_ids, positions

        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        for plan in batch.sequences:
            cu_seqlens_q.append(cu_seqlens_q[-1] + plan.query_token_count)
            cu_seqlens_k.append(cu_seqlens_k[-1] + plan.cached_tokens_after)
        has_paged_context = any(plan.valid_block_ids and (
            plan.query_start > 0
            or plan.cached_tokens_after > plan.query_token_count
            or not plan.write_kv
        ) for plan in batch.sequences)
        set_context(
            True,
            self._to_cuda(cu_seqlens_q, torch.int32),
            self._to_cuda(cu_seqlens_k, torch.int32),
            max(plan.query_token_count for plan in batch.sequences),
            max(plan.cached_tokens_after for plan in batch.sequences),
            slot_mapping,
            None,
            self.stage_block_tables(valid_tables) if has_paged_context else None,
            sample_indices,
        )
        return input_ids, positions

    def _prepare_decode_batch(self, batch: SchedulerBatch):
        """Stage the one-token Decode shape without the generic span builder."""

        plans = batch.sequences
        input_ids = self._to_cuda(
            [plan.sequence.last_token for plan in plans], torch.int64
        )
        positions = self._to_cuda(
            [plan.query_start for plan in plans], torch.int64
        )
        slot_mapping = self._to_cuda(
            [plan.slot_mapping[0] for plan in plans], torch.int32
        )
        context_lens = self._to_cuda(
            [plan.cached_tokens_after for plan in plans], torch.int32
        )
        sample_rows = [target.query_row for target in batch.sample_targets]
        sample_indices = (
            None
            if sample_rows == list(range(len(plans)))
            else self._to_cuda(sample_rows, torch.int64)
        )
        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=self.stage_block_tables(
                [plan.valid_block_ids for plan in plans]
            ),
            sample_indices=sample_indices,
        )
        return input_ids, positions

    def prepare_scheduled_sample(self, batch: SchedulerBatch):
        return self.prepare_sample([
            batch.sequences[target.sequence_index].sequence
            for target in batch.sample_targets
        ])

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

    def _store_prefix_logits(
        self,
        sequence: Sequence,
        logits: torch.Tensor,
    ) -> None:
        cache = getattr(self, "_prefix_logits_cache", None)
        limit = getattr(self, "_prefix_logits_cache_limit", 0)
        if cache is None or not limit:
            return
        key = tuple(sequence.prompt_token_ids)
        cache[key] = logits.detach().to("cpu", copy=True)
        cache.move_to_end(key)
        while len(cache) > limit:
            cache.popitem(last=False)

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self._prepare_scheduled(
            self._legacy_batch(seqs, is_prefill),
            paged=not is_prefill,
        )
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        if is_prefill and logits is not None:
            for seq, row in zip(seqs, logits):
                if (
                    seq.num_tokens == seq.num_prompt_tokens
                    and seq.num_cached_tokens + seq.num_scheduled_tokens
                    == seq.num_prompt_tokens
                ):
                    self._store_prefix_logits(seq, row)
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
            cached = self._run_cached_prefix_batch(batch, copy_adapter)
            if cached is not None:
                return cached
            if self._can_use_legacy_prefill_fast_path(batch):
                sequences = [plan.sequence for plan in batch.sequences]
                token_ids = self.run(sequences, True)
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
            if not batch.is_prefill:
                input_ids, positions = self._prepare_decode_batch(batch)
            else:
                input_ids, positions = self._prepare_scheduled(
                    batch,
                    paged=use_paged_single_query,
                )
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
            rows = logits if logits is not None else ()
            for target, row in zip(batch.sample_targets, rows):
                plan = batch.sequences[target.sequence_index]
                if (
                    plan.write_kv
                    and plan.cached_tokens_after == plan.sequence.num_prompt_tokens
                    and plan.sequence.num_tokens == plan.sequence.num_prompt_tokens
                ):
                    self._store_prefix_logits(plan.sequence, row)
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

    def _run_cached_prefix_batch(
        self,
        batch: SchedulerBatch,
        copy_adapter: KVBlockCopyAdapter | None,
    ) -> RunnerOutput | None:
        cache = getattr(self, "_prefix_logits_cache", None)
        if (
            not cache
            or not batch.is_prefill
            or len(batch.sample_targets) != len(batch.sequences)
            or tuple(
                target.sequence_index for target in batch.sample_targets
            ) != tuple(range(len(batch.sequences)))
        ):
            return None
        keys = []
        for plan in batch.sequences:
            key = tuple(plan.sequence.prompt_token_ids)
            if not (
                plan.query_token_count == 1
                and not plan.write_kv
                and plan.cached_tokens_after == plan.sequence.num_prompt_tokens
                and plan.sequence.num_tokens == plan.sequence.num_prompt_tokens
                and key in cache
            ):
                return None
            keys.append(key)

        completed = self.execute_cow_actions(batch.cow_actions, copy_adapter)
        logits = torch.stack([cache[key] for key in keys]).to(
            self.kv_cache.device
        )
        for key in keys:
            cache.move_to_end(key)
        temperatures = self.prepare_scheduled_sample(batch)
        token_ids = self.sampler(logits, temperatures).tolist()
        return RunnerOutput(
            batch.batch_id,
            tuple(
                (plan.sequence_id, int(token_id))
                for plan, token_id in zip(batch.sequences, token_ids)
            ),
            completed,
        )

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
