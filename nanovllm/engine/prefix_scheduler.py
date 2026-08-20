from __future__ import annotations

from itertools import count

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.batch import (
    BatchPhase,
    ModelRunnerOutput,
    SampleTarget,
    ScheduledSequence,
    ScheduleBatch,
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

    def __init__(self, config):
        super().__init__(config)
        self.max_num_prefill_tokens = (
            getattr(config, "max_num_prefill_tokens", None)
            or config.max_num_batched_tokens
        )
        self._batch_ids = count(1)
        self._inflight: dict[int, ScheduleBatch] = {}
        self._decode_targets = tuple(
            SampleTarget(index, index) for index in range(self.max_num_seqs)
        )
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

    def schedule(self) -> SchedulerOutput:
        if self._inflight:
            raise RuntimeError("the previous Prefix batch has not been finalized")

        resume_turn = self._single_slot_resume_turn
        try:
            return self._schedule_once()
        except BaseException:
            self._single_slot_resume_turn = resume_turn
            for batch in reversed(tuple(self._inflight.values())):
                self.rollback(batch)
            raise

    def _schedule_once(self) -> SchedulerOutput:
        batches: list[ScheduleBatch] = []
        has_fresh = any(seq.num_completion_tokens == 0 for seq in self.waiting)
        if has_fresh:
            fresh_budget = min(self.max_num_batched_tokens, self.max_num_prefill_tokens)
            while True:
                fresh = self._schedule_prefill(BatchPhase.FRESH_PREFILL, fresh_budget, self.max_num_seqs)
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

            decode = self._schedule_decode(decode_token_budget, decode_seq_budget)
            if decode is not None:
                batches.append(decode)
            if not self.waiting:
                if not batches:
                    raise RuntimeError("no request can make progress under current KV capacity")
                return SchedulerOutput(tuple(batches))

            used_tokens = sum(plan.query_token_count for batch in batches for plan in batch.sequences)
            used_sequences = sum(len(batch.sequences) for batch in batches)
            resume_token_budget = min(
                self.max_num_batched_tokens - used_tokens,
                self.max_num_prefill_tokens,
            )
            resume_seq_budget = self.max_num_seqs - used_sequences
            resume = self._schedule_prefill(BatchPhase.RESUMED_PREFILL, resume_token_budget, resume_seq_budget)
            if resume is not None:
                batches.append(resume)

            if not batches and self.running and resume_only_turn:
                decode = self._schedule_decode(self.max_num_batched_tokens, self.max_num_seqs)
                if decode is not None:
                    batches.append(decode)

        if not batches:
            raise RuntimeError("no request can make progress under current KV capacity")

        output = SchedulerOutput(tuple(batches))
        self._check_budget(output)
        return output

    def _schedule_prefill(
        self,
        phase: BatchPhase,
        token_budget: int,
        sequence_budget: int,
    ) -> ScheduleBatch | None:
        if not self.waiting or token_budget <= 0 or sequence_budget <= 0:
            return None

        plans: list[ScheduledSequence] = []
        provisional: list[Sequence] = []
        query_tokens = 0
        try:
            for seq in self._prefill_candidates(phase, sequence_budget):
                if len(plans) >= sequence_budget:
                    break
                remaining = token_budget - query_tokens
                if remaining <= 0:
                    break

                block_copy = None
                allocated_now = False
                if not seq.block_table:
                    try:
                        allocated, block_copy = self.block_manager.try_allocate(seq)
                    except BaseException:
                        self.block_manager.deallocate(seq)
                        raise
                    if not allocated:
                        continue
                    allocated_now = True
                provisional.append(seq)

                cached_for_query = seq.num_cached_tokens
                if block_copy is not None:
                    cached_for_query = block_copy.block_index * self.block_size + block_copy.num_tokens
                uncached_tokens = seq.num_tokens - cached_for_query
                if uncached_tokens < 0:
                    provisional.pop()
                    if allocated_now:
                        self.block_manager.deallocate(seq)
                    raise RuntimeError("cached Prompt frontier exceeds the request length")

                if uncached_tokens == 0:
                    query_count = 1
                else:
                    default_limit = min(uncached_tokens, remaining)
                    minimum_chunk = max(1, default_limit)
                    priority_limit = self.prefix_coalescer.chunk_limit(seq.seq_id, cached_for_query, minimum_chunk)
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
                plan = ScheduledSequence.from_sequence(seq, self.block_size, query_start, query_count, write_kv)
                plans.append(plan)
                query_tokens += query_count

            if not plans:
                return None
            return self._register_batch(phase, plans)
        except BaseException:
            self._rollback_sequences(phase, provisional)
            raise

    def _schedule_decode(
        self,
        token_budget: int,
        sequence_budget: int,
    ) -> ScheduleBatch | None:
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
                    victim = None
                    for candidate in reversed(self.running):
                        if candidate is seq:
                            continue
                        if all(plan.sequence is not candidate for plan in plans):
                            victim = candidate
                            break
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
                plans.append(ScheduledSequence.for_decode(seq, self.block_size))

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
    ) -> ScheduleBatch:
        if phase is BatchPhase.DECODE:
            copies = ()
            targets = self._decode_targets[:len(plans)]
        else:
            copies = tuple(
                block_copy
                for plan in plans
                if (block_copy := self.block_manager.pending_copy(plan.sequence)) is not None
            )
            target_list = []
            query_row = 0
            for index, plan in enumerate(plans):
                if plan.cached_tokens_after == plan.sequence.num_tokens:
                    target_list.append(SampleTarget(index, query_row + plan.query_token_count - 1))
                query_row += plan.query_token_count
            targets = tuple(target_list)
        batch = ScheduleBatch(next(self._batch_ids), phase, tuple(plans), copies, tuple(targets))
        self._inflight[batch.batch_id] = batch
        return batch

    def update_from_output(
        self,
        batch: ScheduleBatch,
        result: ModelRunnerOutput,
    ) -> list[Sequence]:
        self._validate_output(batch, result)
        if batch.phase is BatchPhase.DECODE:
            return self._commit_decode(batch, result)
        return self._commit_prefill(batch, result)

    def _validate_output(self, batch: ScheduleBatch, result: ModelRunnerOutput) -> None:
        self._require_inflight(batch)
        if result.batch_id != batch.batch_id:
            raise RuntimeError("runner returned a result for another batch")

        if batch.phase is BatchPhase.DECODE:
            if batch.block_copies:
                raise RuntimeError("Decode batches cannot carry block copies")
            if result.completed_copy_ids:
                raise RuntimeError("Decode runner returned unexpected block copies")
            if len(result.samples) != len(batch.sequences):
                raise RuntimeError("runner samples do not match scheduler targets")
            for plan, sample in zip(batch.sequences, result.samples):
                seq_id, _ = sample
                if seq_id != plan.seq_id:
                    raise RuntimeError("runner samples do not match scheduler targets")
                if tuple(plan.sequence.block_table) != plan.block_ids:
                    raise RuntimeError("Sequence block table changed during execution")
            return

        expected_copy_ids = tuple(block_copy.copy_id for block_copy in batch.block_copies)
        expected_sample_ids = tuple(batch.sequences[target.sequence_index].seq_id for target in batch.sample_targets)
        if result.completed_copy_ids != expected_copy_ids:
            raise RuntimeError("runner did not complete every block copy in order")
        if tuple(seq_id for seq_id, _ in result.samples) != expected_sample_ids:
            raise RuntimeError("runner samples do not match scheduler targets")
        for plan in batch.sequences:
            current_blocks = tuple(plan.sequence.block_table[:len(plan.block_ids)])
            if current_blocks != plan.block_ids:
                raise RuntimeError("Sequence block table changed during execution")

        for block_copy in batch.block_copies:
            self.block_manager.validate_copy(block_copy)

    def _commit_decode(self, batch: ScheduleBatch, result: ModelRunnerOutput) -> list[Sequence]:
        rotate_scheduled = len(batch.sequences) < len(self.running)
        finished: list[Sequence] = []
        for plan, sample in zip(batch.sequences, result.samples):
            seq = plan.sequence
            seq.num_cached_tokens = plan.cached_tokens_after
            seq.num_scheduled_tokens = 0
            if self.finish_token(seq, sample[1]):
                finished.append(seq)
            elif rotate_scheduled:
                self.running.remove(seq)
                self.running.append(seq)
        del self._inflight[batch.batch_id]
        return finished

    def _commit_prefill(self, batch: ScheduleBatch, result: ModelRunnerOutput) -> list[Sequence]:
        for block_copy in batch.block_copies:
            self.block_manager.commit_copy(block_copy)

        sample_by_sequence = dict(result.samples)
        finished: list[Sequence] = []
        for plan in batch.sequences:
            seq = plan.sequence
            reached_request_frontier = plan.cached_tokens_after == seq.num_tokens
            published_tokens = min(plan.cached_tokens_after, seq.num_prompt_tokens)
            self.block_manager.publish_computed_prefix(seq, published_tokens)
            self.prefix_coalescer.mark_published(seq.seq_id, published_tokens)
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
            elif seq in self.waiting:
                self.waiting.remove(seq)
                self.waiting.append(seq)

            if seq.seq_id in sample_by_sequence:
                token_id = sample_by_sequence[seq.seq_id]
                if self.finish_token(seq, token_id):
                    finished.append(seq)

        del self._inflight[batch.batch_id]
        return finished

    def rollback(self, batch: ScheduleBatch) -> None:
        self._require_inflight(batch)
        self._rollback_sequences(batch.phase, (plan.sequence for plan in batch.sequences))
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

    def _require_inflight(self, batch: ScheduleBatch) -> ScheduleBatch:
        state = self._inflight.get(batch.batch_id)
        if state is not batch:
            raise RuntimeError("batch is not the current scheduler transaction")
        return state

    def _check_budget(self, output: SchedulerOutput) -> None:
        if output.num_query_tokens > self.max_num_batched_tokens:
            raise RuntimeError("total token budget exceeded")
        if output.num_prefill_query_tokens > self.max_num_prefill_tokens:
            raise RuntimeError("prefill token budget exceeded")
        if output.num_sequences > self.max_num_seqs:
            raise RuntimeError("sequence budget exceeded")

    def _prefill_candidates(
        self,
        phase: BatchPhase,
        max_admissions: int,
    ) -> tuple[Sequence, ...]:
        waiting = tuple(self.waiting)
        if not waiting:
            return ()
        fresh = phase is BatchPhase.FRESH_PREFILL
        phase_candidates = tuple(seq for seq in waiting if (seq.num_completion_tokens == 0) == fresh)
        prefix_width = self.prefix_coalescer.min_prefix_tokens
        if not prefix_width:
            return phase_candidates[:max_admissions]
        eligible = tuple(seq for seq in phase_candidates if self._can_coalesce(seq))
        if len(eligible) < 2:
            return phase_candidates[:max_admissions]
        buckets = set()
        for seq in eligible:
            if seq.num_prompt_tokens < prefix_width:
                continue
            bucket = tuple(seq.token_ids[:prefix_width])
            if bucket in buckets:
                break
            buckets.add(bucket)
        else:
            return phase_candidates[:max_admissions]

        views = {seq.seq_id: self._prefix_request(seq) for seq in eligible}
        active_views = tuple(views[seq.seq_id] for seq in eligible if seq.block_table)
        ready_views = tuple(views[seq.seq_id] for seq in eligible if not seq.block_table)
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
                for seq in eligible
                if seq.seq_id in eligible_ids
            )
        )
        by_id = {seq.seq_id: seq for seq in eligible}
        ordered_sequences = tuple(by_id[item.request_id] for item in ordered)
        selected_ids = {seq.seq_id for seq in ordered_sequences}
        ordered_iter = iter(ordered_sequences)
        merged = []
        for seq in phase_candidates:
            if not self._can_coalesce(seq):
                merged.append(seq)
            elif seq.seq_id in selected_ids:
                merged.append(next(ordered_iter))
        return tuple(merged)

    def _prefix_request(self, seq: Sequence) -> PrefixRequest:
        cached_tokens = self.block_manager.match_prefix(seq.prompt_token_ids, touch=False)
        return PrefixRequest(seq.seq_id, tuple(seq.prompt_token_ids), cached_tokens)

    def _can_coalesce(self, seq: Sequence) -> bool:
        limit = self._coalescing_max_output_tokens
        return not limit or seq.max_tokens <= limit

    def preempt(self, seq: Sequence):
        self.prefix_coalescer.discard(seq.seq_id)
        super().preempt(seq)
