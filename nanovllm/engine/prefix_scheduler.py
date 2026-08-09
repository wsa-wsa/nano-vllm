from __future__ import annotations

from dataclasses import dataclass
from itertools import count

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.batch import (
    BatchPhase,
    COWAction,
    RunnerOutput,
    SampleTarget,
    ScheduledSequence,
    SchedulerBatch,
    SchedulerOutput,
)
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.prefix_coalescer import (
    AdmissionPlan,
    PrefixCoalescer,
    PrefixRequest,
)


@dataclass(slots=True)
class _InflightBatch:
    batch: SchedulerBatch
    newly_allocated: frozenset[int]
    appended_block: frozenset[int]


class PrefixScheduler(Scheduler):
    """TP=1 scheduler using explicit, transactional execution batches."""

    block_manager_cls = PrefixBlockManager

    def __init__(self, config):
        super().__init__(config)
        self.max_num_prefill_tokens = (
            getattr(config, "max_num_prefill_tokens", None)
            or config.max_num_batched_tokens
        )
        self._step_ids = count(1)
        self._batch_ids = count(1)
        self._inflight: dict[int, _InflightBatch] = {}
        self.executed_prefill_query_tokens = 0
        self.prefix_coalescer = PrefixCoalescer(
            getattr(config, "prefix_coalescing_min_tokens", 256),
            min_saved_tokens=getattr(
                config,
                "prefix_coalescing_min_saved_tokens",
                0,
            ),
        )
        self.last_coalescing_plan = AdmissionPlan((), (), ())
        self._single_slot_resume_turn = False

    def schedule(self) -> SchedulerOutput:
        if self._inflight:
            raise RuntimeError("the previous Prefix batch has not been finalized")

        resume_turn = self._single_slot_resume_turn
        try:
            return self._build_schedule()
        except BaseException:
            self._single_slot_resume_turn = resume_turn
            for state in reversed(tuple(self._inflight.values())):
                if state.batch.batch_id in self._inflight:
                    self.rollback_batch(state.batch)
            raise

    def _build_schedule(self) -> SchedulerOutput:

        batches: list[SchedulerBatch] = []
        has_fresh = any(seq.num_completion_tokens == 0 for seq in self.waiting)
        if has_fresh:
            fresh = self._schedule_waiting(
                BatchPhase.FRESH_PREFILL,
                min(self.max_num_batched_tokens, self.max_num_prefill_tokens),
                self.max_num_seqs,
            )
            while fresh is None and self.running:
                self.preempt(self.running.pop())
                fresh = self._schedule_waiting(
                    BatchPhase.FRESH_PREFILL,
                    min(self.max_num_batched_tokens, self.max_num_prefill_tokens),
                    self.max_num_seqs,
                )
            if fresh is not None:
                batches.append(fresh)
        else:
            has_resume = any(
                seq.num_completion_tokens > 0 for seq in self.waiting
            )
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
            raise RuntimeError("no request can make progress under current KV capacity")

        output = SchedulerOutput(next(self._step_ids), tuple(batches))
        self._validate_budget(output)
        return output

    def _schedule_waiting(
        self,
        phase: BatchPhase,
        token_budget: int,
        sequence_budget: int,
    ) -> SchedulerBatch | None:
        if not self.waiting or token_budget <= 0 or sequence_budget <= 0:
            return None

        plans: list[ScheduledSequence] = []
        actions: list[COWAction] = []
        targets: list[SampleTarget] = []
        newly_allocated: set[int] = set()
        provisional: list[tuple[Sequence, bool, COWAction | None]] = []
        query_tokens = 0
        try:
            for seq in self._coalesced_waiting_candidates(phase, sequence_budget):
                seq_phase = (
                    BatchPhase.FRESH_PREFILL
                    if seq.num_completion_tokens == 0
                    else BatchPhase.RESUMED_PREFILL
                )
                if seq_phase is not phase:
                    raise RuntimeError("coalescer returned a request from another phase")
                if len(plans) >= sequence_budget:
                    break
                remaining = token_budget - query_tokens
                if remaining <= 0:
                    break

                action = None
                allocated_now = False
                if not seq.block_table:
                    num_cached_blocks = self.block_manager.can_allocate(seq)
                    if num_cached_blocks == -1:
                        continue
                    try:
                        action = self.block_manager.allocate(seq, num_cached_blocks)
                    except BaseException:
                        pending = self.block_manager.pending_cow(seq)
                        if pending is not None:
                            self.block_manager.rollback_cow(pending)
                        elif seq.block_table:
                            self.block_manager.deallocate(seq)
                        raise
                    allocated_now = True
                    newly_allocated.add(seq.seq_id)
                provisional.append((seq, allocated_now, action))

                cached_for_query = (
                    action.cached_tokens_on_commit
                    if action is not None
                    else seq.num_cached_tokens
                )
                uncached_tokens = seq.num_tokens - cached_for_query
                if uncached_tokens < 0:
                    provisional.pop()
                    newly_allocated.discard(seq.seq_id)
                    self._undo_new_admission(seq, allocated_now, action)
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
                    newly_allocated.discard(seq.seq_id)
                    self._undo_new_admission(seq, allocated_now, action)
                    continue
                if query_count <= 0:
                    provisional.pop()
                    newly_allocated.discard(seq.seq_id)
                    self._undo_new_admission(seq, allocated_now, action)
                    break

                if uncached_tokens == 0:
                    query_start = seq.num_tokens - 1
                    write_kv = False
                    scheduled_tokens = 0
                    cached_after = seq.num_tokens
                else:
                    query_start = cached_for_query
                    write_kv = True
                    scheduled_tokens = query_count
                    cached_after = query_start + query_count

                seq.num_scheduled_tokens = scheduled_tokens
                plan = ScheduledSequence.from_sequence(
                    seq,
                    block_size=self.block_size,
                    query_start=query_start,
                    query_token_count=query_count,
                    kv_context_len=cached_after,
                    cached_tokens_before=seq.num_cached_tokens,
                    cached_tokens_after=cached_after,
                    write_kv=write_kv,
                )
                row_start = query_tokens
                plans.append(plan)
                if action is not None:
                    actions.append(action)
                if cached_after == seq.num_tokens:
                    targets.append(
                        SampleTarget(len(plans) - 1, row_start + query_count - 1)
                    )
                query_tokens += query_count

            if not plans:
                return None
            batch = SchedulerBatch(
                next(self._batch_ids),
                phase,
                tuple(plans),
                tuple(actions),
                tuple(targets),
            )
            self._inflight[batch.batch_id] = _InflightBatch(
                batch,
                frozenset(newly_allocated),
                frozenset(),
            )
            return batch
        except BaseException:
            for seq, allocated_now, action in reversed(provisional):
                if allocated_now:
                    pending = self.block_manager.pending_cow(seq)
                    if action is not None and pending is not None:
                        self.block_manager.rollback_cow(action)
                    elif seq.block_table:
                        self.block_manager.deallocate(seq)
                seq.num_scheduled_tokens = 0
                self.prefix_coalescer.discard(seq.seq_id)
            raise

    def _schedule_decode(
        self,
        token_budget: int,
        sequence_budget: int,
    ) -> SchedulerBatch | None:
        if not self.running or token_budget <= 0 or sequence_budget <= 0:
            return None
        plans: list[ScheduledSequence] = []
        targets: list[SampleTarget] = []
        appended_block: set[int] = set()
        provisional: list[tuple[Sequence, bool]] = []

        try:
            for seq in tuple(self.running):
                if seq not in self.running:
                    continue
                if len(plans) >= min(sequence_budget, token_budget):
                    break
                if not self.block_manager.can_append(seq):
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
                    if not self.block_manager.can_append(seq):
                        self.running.remove(seq)
                        self.preempt(seq)
                        continue

                old_table_len = len(seq.block_table)
                self.block_manager.may_append(seq)
                appended_now = len(seq.block_table) != old_table_len
                if appended_now:
                    appended_block.add(seq.seq_id)
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                provisional.append((seq, appended_now))
                plan = ScheduledSequence.from_sequence(
                    seq,
                    block_size=self.block_size,
                    query_start=seq.num_tokens - 1,
                    query_token_count=1,
                    kv_context_len=seq.num_tokens,
                    cached_tokens_before=seq.num_cached_tokens,
                    cached_tokens_after=seq.num_tokens,
                )
                plans.append(plan)
                targets.append(SampleTarget(len(plans) - 1, len(plans) - 1))

            if not plans:
                return None
            batch = SchedulerBatch(
                next(self._batch_ids),
                BatchPhase.DECODE,
                tuple(plans),
                sample_targets=tuple(targets),
            )
            self._inflight[batch.batch_id] = _InflightBatch(
                batch,
                frozenset(),
                frozenset(appended_block),
            )
            return batch
        except BaseException:
            for seq, appended_now in reversed(provisional):
                if appended_now:
                    if seq in self.running:
                        self.running.remove(seq)
                    self.preempt(seq)
                seq.num_scheduled_tokens = 0
            raise

    def commit_batch(
        self,
        batch: SchedulerBatch,
        result: RunnerOutput,
    ) -> list[Sequence]:
        state = self._get_inflight(batch)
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
                seq.append_token(token_id)
                if (
                    (not seq.ignore_eos and token_id == self.eos)
                    or seq.num_completion_tokens == seq.max_tokens
                ):
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.deallocate(seq)
                    if seq in self.running:
                        self.running.remove(seq)
                    self.prefix_coalescer.discard(seq.seq_id)
                    finished.append(seq)

            if (
                batch.phase is BatchPhase.DECODE
                and not seq.is_finished
                and seq in self.running
            ):
                self.running.remove(seq)
                self.running.append(seq)

        if batch.is_prefill:
            self.executed_prefill_query_tokens += sum(
                plan.query_token_count for plan in batch.sequences
            )
        del self._inflight[batch.batch_id]
        return finished

    def rollback_batch(self, batch: SchedulerBatch) -> None:
        state = self._get_inflight(batch)
        actions_by_sequence = {
            action.sequence_id: action for action in batch.cow_actions
        }
        for plan in reversed(batch.sequences):
            seq = plan.sequence
            action = actions_by_sequence.get(seq.seq_id)
            if action is not None and self.block_manager.pending_cow(seq) is not None:
                self.block_manager.rollback_cow(action)
            elif seq.seq_id in state.newly_allocated and seq.block_table:
                self.block_manager.deallocate(seq)
            elif seq.seq_id in state.appended_block:
                if seq in self.running:
                    self.running.remove(seq)
                self.preempt(seq)
            seq.num_scheduled_tokens = 0
            self.prefix_coalescer.discard(seq.seq_id)
        del self._inflight[batch.batch_id]

    def _get_inflight(self, batch: SchedulerBatch) -> _InflightBatch:
        state = self._inflight.get(batch.batch_id)
        if state is None or state.batch is not batch:
            raise RuntimeError("batch is not the current scheduler transaction")
        return state

    def _undo_new_admission(
        self,
        seq: Sequence,
        allocated_now: bool,
        action: COWAction | None,
    ) -> None:
        if not allocated_now:
            return
        if action is not None:
            self.block_manager.rollback_cow(action)
        else:
            self.block_manager.deallocate(seq)
        seq.num_scheduled_tokens = 0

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
        active = tuple(seq for seq in phase_candidates if seq.block_table)
        ready = tuple(seq for seq in phase_candidates if not seq.block_table)
        active_views = tuple(self._prefix_request(seq) for seq in active)
        ready_views = tuple(self._prefix_request(seq) for seq in ready)
        plan = self.prefix_coalescer.plan_admissions(
            ready_views,
            active_views,
            max(0, max_admissions - len(active)),
        )
        self.last_coalescing_plan = plan
        eligible_ids = {
            *(item.request_id for item in active_views),
            *(item.request_id for item in plan.admitted),
        }
        ordered = self.prefix_coalescer.order_prefills(
            tuple(
                self._prefix_request(seq)
                for seq in phase_candidates
                if seq.seq_id in eligible_ids
            )
        )
        by_id = {seq.seq_id: seq for seq in phase_candidates}
        return tuple(by_id[item.request_id] for item in ordered)

    def _prefix_request(self, seq: Sequence) -> PrefixRequest:
        return PrefixRequest(
            request_id=seq.seq_id,
            namespace=self.block_manager.default_namespace,
            prompt_token_ids=tuple(seq.prompt_token_ids),
            computed_tokens=min(seq.num_cached_tokens, seq.num_prompt_tokens),
            cached_tokens=self.block_manager.cached_prefix_tokens(
                seq.prompt_token_ids,
                touch=False,
            ),
        )

    def preempt(self, seq: Sequence):
        self.prefix_coalescer.discard(seq.seq_id)
        super().preempt(seq)
