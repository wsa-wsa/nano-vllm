from __future__ import annotations

from collections import Counter
from itertools import count

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.pinned_kv_pool import PinnedKVPool
from nanovllm.engine.kv_transfer import KVTransferAction, KVTransferKind
from nanovllm.engine.kv_materialization import (
    KVMaterializationPolicy,
    MaterializationDecision,
    MaterializationKind,
    MaterializationReason,
    MaterializationSnapshot,
)
from nanovllm.engine.batch import (
    BatchPhase,
    RunnerOutput,
    SampleTarget,
    ScheduledSequence,
    SchedulerBatch,
    SchedulerOutput,
)
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.prefix_coalescer import (
    PrefixCoalescer,
    PrefixRequest,
)


class PrefixScheduler(Scheduler):
    """TP=1 scheduler using explicit, transactional execution batches."""

    block_manager_cls = PrefixBlockManager

    def __init__(
        self,
        config,
        pinned_kv_pool: PinnedKVPool | None = None,
        materialization_policy: KVMaterializationPolicy | None = None,
    ):
        super().__init__(config)
        self.block_manager.pinned_kv_pool = pinned_kv_pool
        self.materialization_policy = (
            materialization_policy or KVMaterializationPolicy(
                max_restore_output_tokens=getattr(
                    config,
                    "cpu_kv_cache_max_restore_output_tokens",
                    64,
                )
            )
            if pinned_kv_pool is not None
            else None
        )
        self.last_materialization_decisions: tuple[
            tuple[int, MaterializationDecision], ...
        ] = ()
        self._pending_failure_decisions: list[
            tuple[int, MaterializationDecision]
        ] = []
        self.max_num_prefill_tokens = (
            getattr(config, "max_num_prefill_tokens", None)
            or config.max_num_batched_tokens
        )
        self._batch_ids = count(1)
        self._inflight: dict[int, SchedulerBatch] = {}
        self.prefix_coalescer = PrefixCoalescer(
            getattr(config, "prefix_coalescing_min_tokens", 256),
            min_saved_tokens=getattr(
                config,
                "prefix_coalescing_min_saved_tokens",
                0,
            ),
        )
        self._coalescing_max_output_tokens = getattr(
            config,
            "prefix_coalescing_max_output_tokens",
            64,
        )
        self._single_slot_resume_turn = False

    def observe_policy(
        self,
        kind: str,
        amount: int,
        duration_us: int,
    ) -> int | None:
        policy = self.materialization_policy
        if policy is None:
            return None
        observe = getattr(policy, f"observe_{kind}")
        estimate = (
            observe(duration_us)
            if kind == "readonly_query"
            else observe(amount, duration_us)
        )
        self.block_manager.record_policy_observation(
            kind,
            amount,
            duration_us,
            estimate,
        )
        return estimate

    def observe_h2d(self, amount: int, duration_us: int) -> int | None:
        return self.observe_policy("h2d", amount, duration_us)

    def observe_prefill(self, amount: int, duration_us: int) -> int | None:
        return self.observe_policy("prefill", amount, duration_us)

    def observe_readonly_query(self, amount: int, duration_us: int) -> int | None:
        return self.observe_policy("readonly_query", amount, duration_us)

    def handle_recoverable_restore_failure(
        self,
        action: KVTransferAction,
        waiter_ids: tuple[object, ...],
    ) -> tuple[tuple[int, MaterializationDecision], ...]:
        if action.kind is not KVTransferKind.H2D:
            raise ValueError("only an H2D restore can fall back to recompute")
        policy = self.materialization_policy
        pool = self.block_manager.pinned_kv_pool
        if policy is None or pool is None:
            raise RuntimeError("CPU KV failure fallback requires the tier policy")
        sequences = {
            seq.seq_id: seq for seq in (*self.waiting, *self.running)
        }
        decisions = []
        for waiter_id in waiter_ids:
            seq = sequences.get(waiter_id)
            if seq is None:
                continue
            cost = self.block_manager.sequence_materialization_cost(seq)
            if cost is not None:
                restore_bytes, recompute_tokens, _, needs_readonly, _ = cost
            else:
                restore_bytes, recompute_tokens, needs_readonly = (
                    (
                        pool.page_bytes * action.valid_tokens
                        + self.block_size - 1
                    ) // self.block_size,
                    action.valid_tokens,
                    False,
                )
            if not self.block_manager.choose_sequence_recompute(seq):
                continue
            restore_us, recompute_us = policy.estimate(
                MaterializationSnapshot(
                    restore_bytes,
                    recompute_tokens,
                    needs_readonly_query=needs_readonly,
                )
            )
            decisions.append((
                seq.seq_id,
                MaterializationDecision(
                    MaterializationKind.RECOMPUTE,
                    MaterializationReason.TRANSFER_FAILURE,
                    restore_us,
                    recompute_us,
                ),
            ))
        recorded = tuple(decisions)
        if recorded:
            for _, decision in recorded:
                self.block_manager.record_materialization_decision(decision)
            self.last_materialization_decisions += recorded
            self._pending_failure_decisions.extend(recorded)
        return recorded

    def is_finished(self) -> bool:
        return (
            super().is_finished()
            and not self._inflight
            and not self.block_manager.has_pending_transfers()
        )

    def schedule(self) -> SchedulerOutput:
        self.last_materialization_decisions = tuple(
            self._pending_failure_decisions
        )
        self._pending_failure_decisions.clear()
        if self._inflight:
            raise RuntimeError("the previous Prefix batch has not been finalized")

        resume_turn = self._single_slot_resume_turn
        try:
            return self._build_schedule()
        except BaseException:
            self._single_slot_resume_turn = resume_turn
            for batch in reversed(tuple(self._inflight.values())):
                self.rollback_batch(batch)
            raise

    def _build_schedule(self) -> SchedulerOutput:
        resume_turn = self._single_slot_resume_turn
        for _ in range(len(self.block_manager.blocks) + 1):
            self._single_slot_resume_turn = resume_turn
            output = self._build_schedule_once()
            if output is not None:
                return output
        raise RuntimeError("GPU cache drop retry limit was exceeded")

    def _build_schedule_once(self) -> SchedulerOutput | None:
        tier_enabled = self.block_manager.pinned_kv_pool is not None
        has_fresh = any(seq.num_completion_tokens == 0 for seq in self.waiting)
        restore_blocked: tuple[Sequence, ...] = ()
        if tier_enabled:
            restore_actions, restore_blocked = self._prepare_waiting_restore(
                fresh_only=has_fresh
            )
            if restore_actions:
                return SchedulerOutput((), restore_actions)
            if self.block_manager.has_pending_transfers():
                return SchedulerOutput(())
        batches: list[SchedulerBatch] = []
        blocked_allocations = list(restore_blocked)
        restore_blocked_ids = (
            {seq.seq_id for seq in restore_blocked}
            if tier_enabled
            else None
        )
        if has_fresh:
            fresh_budget = min(
                self.max_num_batched_tokens, self.max_num_prefill_tokens
            )
            while True:
                fresh = self._schedule_waiting(
                    BatchPhase.FRESH_PREFILL,
                    fresh_budget,
                    self.max_num_seqs,
                    blocked_allocations,
                    restore_blocked_ids,
                )
                if fresh is not None or not self.running:
                    break
                self.preempt(self.running.pop())
            if fresh is not None:
                batches.append(fresh)
        else:
            has_resume = bool(self.waiting)
            decode_token_budget = self.max_num_batched_tokens
            decode_seq_budget = self.max_num_seqs
            resume_only_turn = False
            if self.running and has_resume:
                if min(self.max_num_batched_tokens, self.max_num_seqs) == 1:
                    resume_only_turn = self._single_slot_resume_turn
                    self._single_slot_resume_turn = not self._single_slot_resume_turn
                    if resume_only_turn:
                        decode_token_budget = decode_seq_budget = 0
                else:
                    decode_token_budget -= 1
                    decode_seq_budget -= 1

            decode = self._schedule_decode(
                decode_token_budget,
                decode_seq_budget,
            )
            if decode is not None:
                batches.append(decode)

            used_tokens = sum(
                plan.query_token_count
                for batch in batches
                for plan in batch.sequences
            )
            used_sequences = sum(len(batch.sequences) for batch in batches)
            resume_token_budget = min(
                self.max_num_batched_tokens - used_tokens,
                self.max_num_prefill_tokens,
            )
            resume_seq_budget = self.max_num_seqs - used_sequences
            resume = self._schedule_waiting(
                BatchPhase.RESUMED_PREFILL,
                resume_token_budget,
                resume_seq_budget,
                blocked_allocations,
                restore_blocked_ids,
            )
            if resume is not None:
                batches.append(resume)

            if not batches and self.running and resume_only_turn:
                decode = self._schedule_decode(
                    self.max_num_batched_tokens,
                    self.max_num_seqs,
                )
                if decode is not None:
                    batches.append(decode)

        if not batches:
            if not self.waiting and not self.running:
                raise RuntimeError("no request is available to schedule")
            action = None
            dropped = 0
            if self.block_manager.pinned_kv_pool is not None:
                if blocked_allocations:
                    action = self.block_manager.prepare_allocation_offload(
                        blocked_allocations[0]
                    )
                else:
                    action = self.block_manager.prepare_pressure_offload()
                if action is not None:
                    return SchedulerOutput((), (action,))
                if self.block_manager.has_pending_transfers():
                    return SchedulerOutput(())
                if blocked_allocations:
                    dropped = self.block_manager.drop_allocation_gpu_cache(
                        blocked_allocations[0]
                    )
                else:
                    dropped = self.block_manager.drop_pressure_gpu_cache()
                if dropped:
                    return None
            raise RuntimeError("no request can make progress under current KV capacity")

        output = SchedulerOutput(tuple(batches))
        self._validate_budget(output)
        return output

    def _schedule_waiting(
        self,
        phase: BatchPhase,
        token_budget: int,
        sequence_budget: int,
        blocked_allocations: list[Sequence] | None = None,
        restore_blocked_ids: set[int] | None = None,
    ) -> SchedulerBatch | None:
        if not self.waiting or token_budget <= 0 or sequence_budget <= 0:
            return None

        plans: list[ScheduledSequence] = []
        provisional: list[Sequence] = []
        query_tokens = 0
        try:
            for seq in self._coalesced_waiting_candidates(phase, sequence_budget):
                if (
                    restore_blocked_ids is not None
                    and seq.seq_id in restore_blocked_ids
                ):
                    continue
                if len(plans) >= sequence_budget:
                    break
                remaining = token_budget - query_tokens
                if remaining <= 0:
                    break

                action = None
                allocated_now = False
                if not seq.block_table:
                    try:
                        allocated, action = self.block_manager.try_allocate(seq)
                    except BaseException:
                        self.block_manager.deallocate(seq)
                        raise
                    if not allocated:
                        if blocked_allocations is not None:
                            blocked_allocations.append(seq)
                        continue
                    allocated_now = True
                provisional.append(seq)

                cached_for_query = (
                    action.logical_block_index * self.block_size
                    + action.valid_tokens
                    if action is not None
                    else seq.num_cached_tokens
                )
                uncached_tokens = seq.num_tokens - cached_for_query
                if uncached_tokens < 0:
                    provisional.pop()
                    if allocated_now:
                        self.block_manager.deallocate(seq)
                    raise RuntimeError(
                        "cached Prompt frontier exceeds the request length"
                    )

                if uncached_tokens == 0:
                    query_count = 1
                else:
                    default_limit = min(uncached_tokens, remaining)
                    priority_limit = self.prefix_coalescer.chunk_limit(
                        seq.seq_id,
                        cached_for_query,
                        max(1, default_limit),
                    )
                    query_count = min(uncached_tokens, remaining, priority_limit)
                if uncached_tokens > remaining and plans:
                    provisional.pop()
                    if allocated_now:
                        self.block_manager.deallocate(seq)
                    continue

                if uncached_tokens == 0:
                    query_start = seq.num_tokens - 1
                    write_kv = False
                    scheduled_tokens = 0
                else:
                    query_start = cached_for_query
                    write_kv = True
                    scheduled_tokens = query_count

                seq.num_scheduled_tokens = scheduled_tokens
                plan = ScheduledSequence.from_sequence(
                    seq,
                    block_size=self.block_size,
                    query_start=query_start,
                    query_token_count=query_count,
                    write_kv=write_kv,
                )
                plans.append(plan)
                query_tokens += query_count

            if not plans:
                return None
            return self._register_batch(phase, plans)
        except BaseException:
            self._rollback_sequences(phase, provisional)
            raise

    def _prepare_waiting_restore(
        self,
        *,
        fresh_only: bool,
    ) -> tuple[tuple[KVTransferAction, ...], tuple[Sequence, ...]]:
        actions: tuple[KVTransferAction, ...] = ()
        joined_actions: tuple[KVTransferAction, ...] | None = None
        blocked: list[Sequence] = []
        joined: list[Sequence] = []
        decisions: list[tuple[int, MaterializationDecision]] = []
        policy = self.materialization_policy
        if policy is None:
            raise RuntimeError("CPU KV restore requires a materialization policy")
        pending_at_start = self.block_manager.has_pending_transfers()
        primary = tuple(
            seq
            for seq in self.waiting
            if not seq.block_table
            and (not fresh_only or seq.num_completion_tokens == 0)
        )
        primary_ids = {seq.seq_id for seq in primary}
        secondary = tuple(
            seq
            for seq in self.waiting
            if not seq.block_table and seq.seq_id not in primary_ids
        )
        costs = {
            seq.seq_id: cost
            for seq in primary + secondary
            if (
                cost := self.block_manager.sequence_materialization_cost(seq)
            ) is not None
        }
        reuse_counts = Counter(cost[4] for cost in costs.values())
        try:
            for seq in primary + secondary:
                if (
                    seq.seq_id not in primary_ids
                    and joined_actions is None
                    and not pending_at_start
                ):
                    continue
                cost = costs.get(seq.seq_id)
                if cost is None:
                    continue
                (
                    restore_bytes,
                    recompute_tokens,
                    active_h2d,
                    needs_readonly,
                    entry_id,
                ) = cost
                if (
                    joined_actions is not None
                    and any(item.entry_id == entry_id for item in joined_actions)
                ):
                    active_h2d = True
                if seq.seq_id not in primary_ids and not active_h2d:
                    continue
                reuse_count = reuse_counts.get(entry_id, 1)
                preferred = None
                if not active_h2d:
                    preferred = policy.choose(
                        MaterializationSnapshot(
                            restore_bytes,
                            recompute_tokens,
                            needs_readonly_query=needs_readonly,
                            reuse_count=reuse_count,
                            output_tokens=seq.max_tokens,
                        )
                    )
                    if preferred.kind is MaterializationKind.RECOMPUTE:
                        decisions.append((seq.seq_id, preferred))
                        self.block_manager.choose_sequence_recompute(seq)
                        continue
                requested, is_leader = (
                    self.block_manager.request_sequence_restores(seq)
                )
                if requested:
                    if is_leader:
                        decision = preferred
                        if (
                            decision is None
                            or decision.kind is not MaterializationKind.RESTORE
                        ):
                            raise RuntimeError(
                                "restore leader has no RESTORE decision"
                            )
                    else:
                        decision = policy.choose(
                            MaterializationSnapshot(
                                restore_bytes,
                                recompute_tokens,
                                join_admissible=True,
                                needs_readonly_query=needs_readonly,
                                reuse_count=reuse_count,
                                output_tokens=seq.max_tokens,
                            )
                        )
                    decisions.append((seq.seq_id, decision))
                    if joined_actions is not None and requested != joined_actions:
                        raise RuntimeError(
                            "one schedule cannot mix different KV restore runs"
                        )
                    joined_actions = requested
                    if is_leader:
                        if actions:
                            raise RuntimeError(
                                "one schedule cannot lead different KV restore runs"
                            )
                        actions = requested
                    joined.append(seq)
                    continue
                still_needs_restore = (
                    self.block_manager.sequence_needs_restore(seq)
                )
                decision = policy.choose(
                    MaterializationSnapshot(
                        restore_bytes,
                        recompute_tokens,
                        restore_admissible=False,
                        capacity_wait=(
                            still_needs_restore
                            and self.block_manager.has_pending_transfers()
                        ),
                        needs_readonly_query=needs_readonly,
                        reuse_count=reuse_count,
                        output_tokens=seq.max_tokens,
                    )
                )
                decisions.append((seq.seq_id, decision))
                if decision.kind is MaterializationKind.RECOMPUTE:
                    self.block_manager.choose_sequence_recompute(seq)
                elif decision.kind is MaterializationKind.WAIT_CAPACITY:
                    blocked.append(seq)
                else:
                    raise RuntimeError(
                        "inadmissible restore received an invalid decision"
                    )
        except BaseException:
            for seq in reversed(joined):
                self.block_manager.cancel_sequence_restores(seq)
            raise
        if decisions:
            for _, decision in decisions:
                self.block_manager.record_materialization_decision(decision)
            self.last_materialization_decisions += tuple(decisions)
        return actions, tuple(blocked)

    def _schedule_decode(
        self,
        token_budget: int,
        sequence_budget: int,
    ) -> SchedulerBatch | None:
        if not self.running or token_budget <= 0 or sequence_budget <= 0:
            return None
        plans: list[ScheduledSequence] = []
        provisional: list[Sequence] = []

        try:
            for seq in tuple(self.running):
                if seq not in self.running:
                    continue
                if len(plans) >= min(sequence_budget, token_budget):
                    break
                if not self.block_manager.try_append(seq):
                    victim = next(
                        (
                            candidate
                            for candidate in reversed(self.running)
                            if candidate is not seq
                            and all(plan.sequence is not candidate for plan in plans)
                        ),
                        None,
                    )
                    if victim is not None:
                        self.running.remove(victim)
                        self.preempt(victim)
                    if not self.block_manager.try_append(seq):
                        self.running.remove(seq)
                        self.preempt(seq)
                        continue

                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                provisional.append(seq)
                plan = ScheduledSequence.from_sequence(
                    seq,
                    block_size=self.block_size,
                    query_start=seq.num_tokens - 1,
                    query_token_count=1,
                )
                plans.append(plan)

            if not plans:
                return None
            return self._register_batch(BatchPhase.DECODE, plans)
        except BaseException:
            self._rollback_sequences(BatchPhase.DECODE, provisional)
            raise

    def _register_batch(
        self,
        phase: BatchPhase,
        plans: list[ScheduledSequence],
    ) -> SchedulerBatch:
        actions = (
            ()
            if phase is BatchPhase.DECODE
            else tuple(
                action
                for plan in plans
                if (
                    action := self.block_manager.pending_cow(plan.sequence)
                ) is not None
            )
        )
        targets = []
        query_row = 0
        for index, plan in enumerate(plans):
            if plan.cached_tokens_after == plan.sequence.num_tokens:
                targets.append(
                    SampleTarget(index, query_row + plan.query_token_count - 1)
                )
            query_row += plan.query_token_count
        batch = SchedulerBatch(
            next(self._batch_ids), phase, tuple(plans), actions, tuple(targets)
        )
        self._inflight[batch.batch_id] = batch
        return batch

    def commit_batch(
        self,
        batch: SchedulerBatch,
        result: RunnerOutput,
    ) -> list[Sequence]:
        self._get_inflight(batch)
        expected_transactions = tuple(
            action.transaction_id for action in batch.cow_actions
        )
        expected_sample_ids = tuple(
            batch.sequences[target.sequence_index].sequence_id
            for target in batch.sample_targets
        )
        if result.batch_id != batch.batch_id:
            raise RuntimeError("runner returned a result for another batch")
        if result.completed_cow_transaction_ids != expected_transactions:
            raise RuntimeError("runner did not complete every COW action in order")
        if tuple(seq_id for seq_id, _ in result.samples) != expected_sample_ids:
            raise RuntimeError("runner samples do not match scheduler targets")
        for plan in batch.sequences:
            if tuple(plan.sequence.block_table[:len(plan.valid_block_ids)]) != (
                plan.valid_block_ids
            ):
                raise RuntimeError("Sequence block table changed during execution")

        if batch.phase is BatchPhase.DECODE:
            if batch.cow_actions:
                raise RuntimeError("Decode batches cannot carry COW transactions")
            sample_by_sequence = dict(result.samples)
            rotate_scheduled = len(batch.sequences) < len(self.running)
            finished: list[Sequence] = []
            for plan in batch.sequences:
                seq = plan.sequence
                seq.num_cached_tokens = plan.cached_tokens_after
                seq.num_scheduled_tokens = 0
                if self.finish_token(seq, sample_by_sequence[seq.seq_id]):
                    finished.append(seq)
                elif rotate_scheduled:
                    self.running.remove(seq)
                    self.running.append(seq)
            del self._inflight[batch.batch_id]
            return finished

        for action in batch.cow_actions:
            self.block_manager.validate_cow(action)

        for action in batch.cow_actions:
            self.block_manager.commit_cow(action)

        sample_by_sequence = dict(result.samples)
        finished: list[Sequence] = []
        for plan in batch.sequences:
            seq = plan.sequence
            reached_request_frontier = plan.cached_tokens_after == seq.num_tokens
            self.block_manager.publish_computed_prefix(
                seq,
                min(plan.cached_tokens_after, seq.num_prompt_tokens),
            )
            if batch.is_prefill:
                self.prefix_coalescer.mark_published(
                    seq.seq_id,
                    min(plan.cached_tokens_after, seq.num_prompt_tokens),
                )
            seq.num_cached_tokens = plan.cached_tokens_after
            seq.num_scheduled_tokens = 0

            if reached_request_frontier:
                if seq in self.waiting:
                    self.waiting.remove(seq)
                if seq not in self.running:
                    self.running.append(seq)
                seq.status = SequenceStatus.RUNNING
                seq.is_prefill = False
                self.prefix_coalescer.discard(seq.seq_id)
            elif batch.is_prefill and seq in self.waiting:
                self.waiting.remove(seq)
                self.waiting.append(seq)

            if seq.seq_id in sample_by_sequence:
                token_id = sample_by_sequence[seq.seq_id]
                if self.finish_token(seq, token_id):
                    finished.append(seq)

            if (
                batch.phase is BatchPhase.DECODE
                and not seq.is_finished
                and seq in self.running
            ):
                self.running.remove(seq)
                self.running.append(seq)

        del self._inflight[batch.batch_id]
        return finished

    def rollback_batch(self, batch: SchedulerBatch) -> None:
        self._get_inflight(batch)
        self._rollback_sequences(
            batch.phase, (plan.sequence for plan in batch.sequences)
        )
        del self._inflight[batch.batch_id]

    def _rollback_sequences(self, phase: BatchPhase, sequences) -> None:
        for seq in reversed(tuple(sequences)):
            if phase is BatchPhase.DECODE and len(seq) % self.block_size == 1:
                if seq in self.running:
                    self.running.remove(seq)
                self.preempt(seq)
            elif phase is not BatchPhase.DECODE and seq.block_table:
                self.block_manager.deallocate(seq)
            seq.num_scheduled_tokens = 0
            self.prefix_coalescer.discard(seq.seq_id)

    def _get_inflight(self, batch: SchedulerBatch) -> SchedulerBatch:
        state = self._inflight.get(batch.batch_id)
        if state is not batch:
            raise RuntimeError("batch is not the current scheduler transaction")
        return state

    def _validate_budget(self, output: SchedulerOutput) -> None:
        if output.num_query_tokens > self.max_num_batched_tokens:
            raise RuntimeError("total token budget exceeded")
        if output.num_prefill_query_tokens > self.max_num_prefill_tokens:
            raise RuntimeError("prefill token budget exceeded")
        if output.num_sequences > self.max_num_seqs:
            raise RuntimeError("sequence budget exceeded")

    def _coalesced_waiting_candidates(
        self,
        phase: BatchPhase,
        max_admissions: int,
    ) -> tuple[Sequence, ...]:
        waiting = tuple(self.waiting)
        if not waiting:
            return ()
        phase_candidates = tuple(
            seq
            for seq in waiting
            if (
                (seq.num_completion_tokens == 0)
                == (phase is BatchPhase.FRESH_PREFILL)
            )
        )
        prefix_width = self.prefix_coalescer.min_prefix_tokens
        if not prefix_width:
            return phase_candidates[:max_admissions]
        buckets = set()
        for seq in phase_candidates:
            if seq.num_prompt_tokens < prefix_width:
                continue
            bucket = tuple(seq.token_ids[:prefix_width])
            if bucket in buckets:
                break
            buckets.add(bucket)
        else:
            return phase_candidates[:max_admissions]

        views = {
            seq.seq_id: self._prefix_request(seq) for seq in phase_candidates
        }
        active_views = tuple(
            views[seq.seq_id] for seq in phase_candidates if seq.block_table
        )
        ready_views = tuple(
            views[seq.seq_id] for seq in phase_candidates if not seq.block_table
        )
        admitted = self.prefix_coalescer.plan_admissions(
            ready_views,
            active_views,
            max(0, max_admissions - len(active_views)),
        )
        eligible_ids = {
            *(item.request_id for item in active_views),
            *(item.request_id for item in admitted),
        }
        ordered = self.prefix_coalescer.order_prefills(
            tuple(
                views[seq.seq_id]
                for seq in phase_candidates
                if seq.seq_id in eligible_ids
            )
        )
        by_id = {seq.seq_id: seq for seq in phase_candidates}
        return tuple(by_id[item.request_id] for item in ordered)

    def _prefix_request(self, seq: Sequence) -> PrefixRequest:
        cached_tokens = self.block_manager.cached_prefix_tokens(
            seq.prompt_token_ids,
            touch=False,
        )
        output_limit = self._coalescing_max_output_tokens
        if output_limit and seq.max_tokens > output_limit:
            cached_tokens = seq.num_prompt_tokens
        return PrefixRequest(
            request_id=seq.seq_id,
            namespace=self.block_manager.default_namespace,
            prompt_token_ids=tuple(seq.prompt_token_ids),
            cached_tokens=cached_tokens,
        )

    def preempt(self, seq: Sequence):
        self.prefix_coalescer.discard(seq.seq_id)
        super().preempt(seq)
