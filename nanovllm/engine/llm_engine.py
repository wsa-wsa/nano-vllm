import atexit
from dataclasses import fields
from time import perf_counter, perf_counter_ns
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.kv_transfer import (
    KVTransferAction,
    KVTransferCompletion,
    KVTransferKind,
)
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from nanovllm.engine.model_runner import (
    KVTransferQuiescenceError,
    ModelRunner,
)


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        if config.enable_prefix_cache:
            self.scheduler = PrefixScheduler(
                config,
                getattr(self.model_runner, "pinned_kv_pool", None),
            )
        else:
            self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        completion_error = None
        if (
            self.config.enable_prefix_cache
            and self.scheduler.block_manager.pinned_kv_pool is not None
        ):
            try:
                completions = self.model_runner.call("drain_kv_transfers")
                self._finalize_kv_transfers(completions)
            except BaseException as error:
                completion_error = error
        try:
            self.model_runner.call("exit")
        except BaseException as error:
            if completion_error is None:
                completion_error = error
        finally:
            del self.model_runner
            for p in self.ps:
                p.join()
        if completion_error is not None:
            raise completion_error

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def tier_snapshot(self) -> dict[str, object]:
        if not self.config.enable_prefix_cache:
            return {"enabled": False}
        return self.scheduler.block_manager.tier_snapshot()

    def step(self):
        if self.config.enable_prefix_cache:
            return self._prefix_step()
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def _prefix_step(self):
        tier_enabled = self.scheduler.block_manager.pinned_kv_pool is not None
        while True:
            if tier_enabled:
                self._finalize_kv_transfers(
                    self.model_runner.call("poll_kv_transfers", False)
                )
            scheduler_output = self.scheduler.schedule()
            if not tier_enabled:
                break
            if scheduler_output.transfer_actions:
                if scheduler_output.batches:
                    self._abort_prepared_kv_transfers(
                        scheduler_output.transfer_actions
                    )
                    for batch in reversed(scheduler_output.batches):
                        self.scheduler.rollback_batch(batch)
                    raise RuntimeError(
                        "KV transfers must be scheduled without model batches"
                    )
                self._run_kv_transfers(scheduler_output.transfer_actions)
                continue
            if not scheduler_output.batches:
                completions = self.model_runner.call(
                    "poll_kv_transfers", True
                )
                if not completions:
                    raise RuntimeError(
                        "an active KV transfer produced no completion"
                    )
                self._finalize_kv_transfers(completions)
                continue
            break

        finished = []
        for batch_index, batch in enumerate(scheduler_output.batches):
            observed_prefill_tokens = (
                sum(
                    plan.query_token_count
                    for plan in batch.sequences
                    if plan.write_kv
                )
                if tier_enabled and batch.is_prefill and batch.sample_targets
                else 0
            )
            readonly_context_tokens = 0
            if (
                tier_enabled
                and batch.is_prefill
                and len(batch.sequences) == 1
                and len(batch.sample_targets) == 1
            ):
                plan = batch.sequences[0]
                if (
                    plan.query_token_count == 1
                    and not plan.write_kv
                    and plan.cached_tokens_after
                    == plan.sequence.num_prompt_tokens
                ):
                    readonly_context_tokens = plan.cached_tokens_after
            started_ns = None
            try:
                if observed_prefill_tokens or readonly_context_tokens:
                    started_ns = perf_counter_ns()
                result = self.model_runner.call("run_batch", batch)
                finished_ns = (
                    perf_counter_ns()
                    if started_ns is not None
                    else None
                )
                finished.extend(self.scheduler.commit_batch(batch, result))
                if started_ns is not None and finished_ns is not None:
                    duration_us = max(
                        1,
                        (finished_ns - started_ns + 999) // 1_000,
                    )
                if observed_prefill_tokens:
                    self.scheduler.observe_prefill(
                        observed_prefill_tokens,
                        duration_us,
                    )
                elif readonly_context_tokens:
                    self.scheduler.observe_readonly_query(
                        readonly_context_tokens,
                        duration_us,
                    )
            except BaseException:
                for pending in reversed(scheduler_output.batches[batch_index:]):
                    if pending.batch_id in self.scheduler._inflight:
                        self.scheduler.rollback_batch(pending)
                raise
        if scheduler_output.num_prefill_query_tokens:
            num_tokens = scheduler_output.num_prefill_query_tokens
        else:
            num_tokens = -scheduler_output.num_sequences
        outputs = [
            (seq.seq_id, seq.completion_token_ids)
            for seq in finished
        ]
        return outputs, num_tokens

    def _run_kv_transfers(
        self,
        actions: tuple[KVTransferAction, ...],
    ) -> None:
        manager = self.scheduler.block_manager
        for index, action in enumerate(actions):
            started_ns = None
            try:
                if action.kind is KVTransferKind.H2D:
                    started_ns = perf_counter_ns()
                accepted = self.model_runner.call(
                    "enqueue_kv_transfer", action
                )
                if not accepted:
                    raise RuntimeError("the Runner rejected a prepared KV transfer")
            except KVTransferQuiescenceError:
                self._abort_prepared_kv_transfers(actions[index + 1:])
                raise
            except BaseException:
                self._abort_prepared_kv_transfers(actions[index:])
                raise
            try:
                manager.mark_transfer_submitted(action)
            except BaseException as mark_error:
                try:
                    completion = self._wait_for_kv_transfer(action)
                    state = manager.pending_transfer_state(action)
                    if state == "submitted":
                        self._finalize_kv_transfer(completion)
                        self._observe_h2d_transfer(action, completion, started_ns)
                    elif state == "prepared":
                        manager.abort_prepared_transfer(action)
                except BaseException as cleanup_error:
                    self._abort_prepared_kv_transfers(actions[index + 1:])
                    if manager.pending_transfer_state(action) is not None:
                        raise cleanup_error from mark_error
                    add_note = getattr(mark_error, "add_note", None)
                    if callable(add_note):
                        add_note(
                            "KV transfer cleanup also raised: "
                            f"{cleanup_error!r}"
                        )
                    raise mark_error
                self._abort_prepared_kv_transfers(actions[index + 1:])
                raise mark_error
            try:
                completion = self._wait_for_kv_transfer(action)
                self._finalize_kv_transfer(completion)
                self._observe_h2d_transfer(action, completion, started_ns)
            except BaseException:
                self._abort_prepared_kv_transfers(actions[index + 1:])
                raise

    def _observe_h2d_transfer(
        self,
        action: KVTransferAction,
        completion: KVTransferCompletion,
        started_ns: int | None,
    ) -> None:
        if (
            action.kind is not KVTransferKind.H2D
            or not completion.succeeded
            or started_ns is None
        ):
            return
        pool = self.scheduler.block_manager.pinned_kv_pool
        if pool is None:
            raise RuntimeError("completed H2D transfer has no pinned KV pool")
        duration_us = max(
            1,
            (perf_counter_ns() - started_ns + 999) // 1_000,
        )
        byte_count = (
            pool.page_bytes * action.valid_tokens
            + self.scheduler.block_manager.block_size - 1
        ) // self.scheduler.block_manager.block_size
        self.scheduler.observe_h2d(byte_count, duration_us)

    def _wait_for_kv_transfer(
        self,
        action: KVTransferAction,
    ) -> KVTransferCompletion:
        while True:
            completions = self.model_runner.call("poll_kv_transfers", True)
            if not completions:
                raise RuntimeError("waiting for a KV transfer made no progress")
            matched = None
            for completion in completions:
                if completion.action == action:
                    matched = completion
                else:
                    self._finalize_kv_transfer(completion)
            if matched is not None:
                return matched

    def _finalize_kv_transfers(
        self,
        completions: tuple[KVTransferCompletion, ...],
    ) -> None:
        first_error = None
        for completion in completions:
            try:
                self._finalize_kv_transfer(completion)
            except BaseException as error:
                if first_error is None:
                    first_error = error
                else:
                    add_note = getattr(first_error, "add_note", None)
                    if callable(add_note):
                        add_note(
                            "additional KV completion failure: "
                            f"{error!r}"
                        )
        if first_error is not None:
            raise first_error

    def _finalize_kv_transfer(
        self,
        completion: KVTransferCompletion,
    ) -> None:
        action = completion.action
        if action.kind not in (KVTransferKind.D2H, KVTransferKind.H2D):
            raise RuntimeError("unknown KV transfer completion kind")
        manager = self.scheduler.block_manager
        recoverable_waiters = ()
        try:
            if (
                action.kind is KVTransferKind.H2D
                and not completion.succeeded
                and completion.recoverable
            ):
                recoverable_waiters = manager.restore_waiters(action)
            completed = manager.complete_transfer(completion)
        except BaseException as completion_error:
            state = manager.pending_transfer_state(action)
            try:
                if state == "submitted":
                    manager.complete_transfer(
                        KVTransferCompletion(
                            action,
                            False,
                            "manager_commit_failure",
                        )
                    )
                elif state == "prepared":
                    manager.abort_prepared_transfer(action)
            except BaseException as cleanup_error:
                add_note = getattr(completion_error, "add_note", None)
                if callable(add_note):
                    add_note(
                        "KV transfer rollback also raised: "
                        f"{cleanup_error!r}"
                    )
                if manager.pending_transfer_state(action) is not None:
                    raise cleanup_error from completion_error
            raise completion_error
        if action.kind is KVTransferKind.D2H and completed is not True:
            error = completion.error_class or "unclassified copy failure"
            raise RuntimeError(f"D2H transfer failed: {error}")
        if action.kind is KVTransferKind.D2H:
            manager.drop_offloaded_gpu(action)
        elif not completion.succeeded:
            if completion.recoverable:
                self.scheduler.handle_recoverable_restore_failure(
                    action,
                    recoverable_waiters,
                )
                return
            error = completion.error_class or "unclassified copy failure"
            raise RuntimeError(f"H2D transfer failed: {error}")

    def _abort_prepared_kv_transfers(
        self,
        actions: tuple[KVTransferAction, ...],
    ) -> None:
        for action in reversed(actions):
            self.scheduler.block_manager.abort_prepared_transfer(action)

    def is_finished(self):
        if not self.scheduler.is_finished():
            return False
        if not self.config.enable_prefix_cache:
            return True
        if self.scheduler.block_manager.pinned_kv_pool is None:
            return True
        return not self.model_runner.call("has_pending_kv_transfers")

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
