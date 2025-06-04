from vllm.core.scheduler import (SchedulingBudget, Scheduler, SchedulerOutputs, SchedulerPrefillOutputs,
    SchedulerSwappedInOutputs, PartialPrefillMetadata, SchedulerRunningOutputs, ScheduledSequenceGroup,
    PreemptionMode)
import os
import time
from collections import deque
from typing import Deque, List, Optional, Set, Tuple
import logging
from vllm.sequence import SequenceGroup, SequenceStatus
from vllm.core.interfaces import AllocStatus
logging.basicConfig(level=logging.DEBUG,
                    format='%(levelname)s - %(asctime)s - [%(filename)s:%(lineno)d] - %(message)s')
                    # datefmt='%m-%d %H:%M:%S')
logger = logging.getLogger()

def subtract_reminding_num_prefill_seqs(self):
    self.reminding_num_prefill_seqs -= 1

def patched_can_schedule(self, *, num_new_seqs: int):
    # We allow num_new_tokens to be 0 when the entire sequence has
    # been cached.
    assert num_new_seqs != 0
    return (self.reminding_num_prefill_seqs > 0
            and self.num_curr_seqs + num_new_seqs <= self.max_num_seqs)

def patched_schedule_running(
    self,
    budget: SchedulingBudget,
    curr_loras: Optional[Set[int]],
    enable_chunking: bool = False,
    partial_prefill_metadata: Optional[PartialPrefillMetadata] = None,
) -> SchedulerRunningOutputs:
    """Schedule sequence groups that are running.

    Running queue should include decode and chunked prefill requests.

    Args:
        budget: The scheduling budget. The argument is in-place updated
            when any decodes are preempted.
        curr_loras: Currently batched lora request ids. The argument is
            in-place updated when any decodes are preempted.
        enable_chunking: If True, seq group can be chunked and only a
            chunked number of tokens are scheduled  if
            `budget.num_batched_tokens` has not enough capacity to schedule
            all tokens.
        partial_prefill_metadata: information about the partial prefills
        that are currently running

    Returns:
        SchedulerRunningOutputs.
    """
    ret: SchedulerRunningOutputs = self._scheduler_running_outputs_cache[
        self.cache_id].get_object()
    ret.blocks_to_swap_out.clear()
    ret.blocks_to_copy.clear()
    ret.decode_seq_groups.clear()
    ret.prefill_seq_groups.clear()
    ret.preempted.clear()
    ret.swapped_out.clear()

    ret.num_lookahead_slots = self._get_num_lookahead_slots(
        is_prefill=False, enable_chunking=enable_chunking)

    ret.decode_seq_groups_list.clear()
    ret.prefill_seq_groups_list.clear()

    # Blocks that need to be swapped or copied before model execution.
    blocks_to_swap_out: List[Tuple[int, int]] = ret.blocks_to_swap_out
    blocks_to_copy: List[Tuple[int, int]] = ret.blocks_to_copy

    decode_seq_groups: List[ScheduledSequenceGroup] = ret.decode_seq_groups
    prefill_seq_groups: List[
        ScheduledSequenceGroup] = ret.prefill_seq_groups
    preempted: List[SequenceGroup] = ret.preempted
    swapped_out: List[SequenceGroup] = ret.swapped_out

    running_queue = self.running
    assert len(self._async_stopped) == 0
    while running_queue:

        seq_group = running_queue[0]
        # We discard the cached tokens info here because we don't need it
        # for running sequence:
        #   1. If a sequence is running with chunked prefill, the cached
        #      tokens info was already used for the first prefill.
        #   2. If a sequence is running with non-chunked prefill, then
        #      there it's a decoding sequence, and the cached tokens info is
        #      irrelevant.
        num_uncached_new_tokens, _ = \
            self._get_num_new_uncached_and_cached_tokens(
            seq_group,
            SequenceStatus.RUNNING,
            enable_chunking,
            budget,
            partial_prefill_metadata,
        )
        num_running_tokens = num_uncached_new_tokens
        if num_running_tokens == 0:
            # No budget => Stop
            break

        running_queue.popleft()

        # With async postprocessor, an extra decode run is done
        # to process the final tokens. The check below avoids this extra
        # decode run when the model max len is reached, in order to avoid
        # a memory overflow.
        if (self.use_async_output_proc and seq_group.seqs[0].get_len()
                > self.scheduler_config.max_model_len):
            self._async_stopped.append(seq_group)
            logger.info(f'if (self.use_async_output_proc and seq_group.seqs[0].get_len()')
            continue

        # NOTE(woosuk): Preemption happens only when there is no available
        # slot to keep all the sequence groups in the RUNNING state.
        while not self._can_append_slots(seq_group, enable_chunking):
            budget.subtract_num_batched_tokens(seq_group.request_id,
                                                num_running_tokens)
            num_running_seqs = seq_group.get_max_num_running_seqs()
            budget.subtract_num_seqs(seq_group.request_id,
                                        num_running_seqs)

            if (curr_loras is not None and seq_group.lora_int_id > 0
                    and seq_group.lora_int_id in curr_loras):
                curr_loras.remove(seq_group.lora_int_id)

            # Determine victim sequence
            cont_loop = True
            if running_queue:
                # Preempt the lowest-priority sequence group.
                victim_seq_group = running_queue.pop()
            else:
                # No other sequence group can be preempted.
                # Preempt the current sequence group.
                # Note: This is also where we stop this loop
                # (since there is nothing else to preempt)
                victim_seq_group = seq_group
                cont_loop = False

            # With async postprocessor, before preempting a sequence
            # we need to ensure it has no pending async postprocessor
            do_preempt = True
            if self.use_async_output_proc:
                assert self.output_proc_callback is not None
                self.output_proc_callback(
                    request_id=victim_seq_group.request_id)

                # It may be that the async pending "victim_seq_group"
                # becomes finished, in which case we simply free it.
                if victim_seq_group.is_finished():
                    self._free_finished_seq_group(victim_seq_group)
                    do_preempt = False

            # Do preemption
            if do_preempt:
                preempted_mode = self._preempt(victim_seq_group,
                                                blocks_to_swap_out)
                if preempted_mode == PreemptionMode.RECOMPUTE:
                    preempted.append(victim_seq_group)
                else:
                    swapped_out.append(victim_seq_group)

            if not cont_loop:
                break
        else:
            self._append_slots(seq_group, blocks_to_copy, enable_chunking)
            is_prefill = seq_group.is_prefill()

            scheduled_seq_group: ScheduledSequenceGroup = (
                self._scheduled_seq_group_cache[
                    self.cache_id].get_object())
            scheduled_seq_group.seq_group = seq_group
            if is_prefill:
                scheduled_seq_group.token_chunk_size = num_running_tokens
                prefill_seq_groups.append(scheduled_seq_group)
                ret.prefill_seq_groups_list.append(seq_group)
            else:
                scheduled_seq_group.token_chunk_size = 1
                decode_seq_groups.append(scheduled_seq_group)
                ret.decode_seq_groups_list.append(seq_group)

            budget.add_num_batched_tokens(seq_group.request_id,
                                            num_running_tokens)
            # OPTIMIZATION:  Note that get_max_num_running_seqs is
            # expensive. For the default scheduling chase where
            # enable_chunking is False, num_seqs are updated before running
            # this method, so we don't have to update it again here.
            if enable_chunking:
                num_running_seqs = seq_group.get_max_num_running_seqs()
                budget.add_num_seqs(seq_group.request_id, num_running_seqs)
                if self.enable_adaptive_chunked_prefill and seq_group.is_prefill():
                    budget.subtract_reminding_num_prefill_seqs()
                    if budget.reminding_num_prefill_seqs <= 0:
                        break
            if curr_loras is not None and seq_group.lora_int_id > 0:
                curr_loras.add(seq_group.lora_int_id)

    self._scheduler_running_outputs_cache[self.next_cache_id].reset()
    self._scheduled_seq_group_cache[self.next_cache_id].reset()

    return ret

def patched_schedule_prefills(
    self,
    budget: SchedulingBudget,
    curr_loras: Optional[Set[int]],
    enable_chunking: bool = False,
    partial_prefill_metadata: Optional[PartialPrefillMetadata] = None,
) -> SchedulerPrefillOutputs:
    """Schedule sequence groups that are in prefill stage.

    Note that the current scheduler treats PREEMPTED_FOR_RECOMPUTE
    as a new prefill (that starts from beginning -> most recently generated
    tokens).

    It schedules waiting requests as long as it fits `budget` and
    curr_loras <= max_lora from the scheduling config. The input arguments
    `budget` and `curr_loras` are updated based on scheduled seq_groups.

    Args:
        budget: The scheduling budget. The argument is in-place updated
            when any requests are scheduled.
        curr_loras: Currently batched lora request ids. The argument is
            in-place updated when any requests are scheduled.
        enable_chunking: If True, seq group can be chunked and only a
            chunked number of tokens are scheduled  if
            `budget.num_batched_tokens` has not enough capacity to schedule
            all tokens.
        partial_prefill_metadata: information about the partial prefills
            that are currently running

    Returns:
        SchedulerPrefillOutputs.
    """
    if self.enable_adaptive_chunked_prefill and budget.reminding_num_prefill_seqs <= 0:
        # Do nothing: Can't add any more prefill anyway
        return SchedulerPrefillOutputs(
            seq_groups=[],
            ignored_seq_groups=[],
            num_lookahead_slots=self._get_num_lookahead_slots(
                is_prefill=True, enable_chunking=enable_chunking),
        )
    ignored_seq_groups: List[SequenceGroup] = []
    seq_groups: List[ScheduledSequenceGroup] = []

    waiting_queue = self.waiting

    leftover_waiting_sequences: Deque[SequenceGroup] = deque()
    while self._passed_delay(time.time()) and waiting_queue:
        seq_group = waiting_queue[0]

        waiting_seqs = seq_group.get_seqs(status=SequenceStatus.WAITING)
        assert len(waiting_seqs) == 1, (
            "Waiting sequence group should have only one prompt "
            "sequence.")
        if (partial_prefill_metadata is not None
                and not partial_prefill_metadata.can_schedule(seq_group)):
            leftover_waiting_sequences.appendleft(seq_group)
            waiting_queue.popleft()
            continue
        num_new_tokens_uncached, num_new_tokens_cached = (
            self._get_num_new_uncached_and_cached_tokens(
                seq_group,
                SequenceStatus.WAITING,
                enable_chunking,
                budget,
                partial_prefill_metadata=partial_prefill_metadata,
            ))
        num_new_tokens = num_new_tokens_uncached + num_new_tokens_cached

        if not enable_chunking:
            num_prompt_tokens = waiting_seqs[0].get_len()
            assert num_new_tokens == num_prompt_tokens

        prompt_limit = self._get_prompt_limit(seq_group)
        if num_new_tokens > prompt_limit:
            logger.warning(
                "Input prompt (%d tokens) is too long"
                " and exceeds limit of %d",
                num_new_tokens,
                prompt_limit,
            )
            for seq in waiting_seqs:
                seq.status = SequenceStatus.FINISHED_IGNORED
            ignored_seq_groups.append(seq_group)
            waiting_queue.popleft()
            continue

        num_lookahead_slots: int = 0
        if self.scheduler_config.is_multi_step and enable_chunking:
            num_lookahead_slots = self._get_num_lookahead_slots(
                True, enable_chunking)

        # If the sequence group cannot be allocated, stop.
        can_allocate = self.block_manager.can_allocate(
            seq_group, num_lookahead_slots=num_lookahead_slots)
        if can_allocate == AllocStatus.LATER:
            break
        elif can_allocate == AllocStatus.NEVER:
            logger.warning(
                "Input prompt (%d tokens) + lookahead slots (%d) is "
                "too long and exceeds the capacity of block_manager",
                num_new_tokens,
                num_lookahead_slots,
            )
            for seq in waiting_seqs:
                seq.status = SequenceStatus.FINISHED_IGNORED
            ignored_seq_groups.append(seq_group)
            waiting_queue.popleft()
            continue

        lora_int_id = 0
        if self.lora_enabled:
            lora_int_id = seq_group.lora_int_id
            assert curr_loras is not None
            assert self.lora_config is not None
            if (self.lora_enabled and lora_int_id > 0
                    and lora_int_id not in curr_loras
                    and len(curr_loras) >= self.lora_config.max_loras):
                # We don't have a space for another LoRA, so
                # we ignore this request for now.
                leftover_waiting_sequences.appendleft(seq_group)
                waiting_queue.popleft()
                continue

        num_new_seqs = seq_group.get_max_num_running_seqs()
        if num_new_tokens_uncached == 0 or not budget.can_schedule(
                num_new_seqs=num_new_seqs,
        ):
            break
        # Can schedule this request.
        if curr_loras is not None and lora_int_id > 0:
            curr_loras.add(lora_int_id)
        waiting_queue.popleft()
        self._allocate_and_set_running(seq_group)

        if partial_prefill_metadata is not None:
            partial_prefill_metadata.maybe_increment_partial_prefills(
                seq_group)

        if enable_chunking and self.scheduler_config.is_multi_step:
            blocks_to_copy: List[Tuple[int, int]] = []
            # init_multi_step_from_lookahead_slots happens in append_slots
            self._append_slots(seq_group, blocks_to_copy, enable_chunking)
            # This assert will trip when a copy-on-write happens. This is
            # not a concern as the very first sequence-group block
            # allocation happens above. Still, we have the assert to
            # catch any edge-cases.
            assert not blocks_to_copy
        else:
            seq_group.init_multi_step_from_lookahead_slots(
                num_lookahead_slots,
                num_scheduler_steps=self.scheduler_config.
                num_scheduler_steps,
                is_multi_step=self.scheduler_config.is_multi_step,
                enable_chunking=enable_chunking,
            )

        seq_groups.append(
            ScheduledSequenceGroup(seq_group=seq_group,
                                    token_chunk_size=num_new_tokens))
        budget.add_num_batched_tokens(
            seq_group.request_id,
            num_batched_tokens=num_new_tokens_uncached,
            num_cached_tokens=num_new_tokens_cached,
        )
        budget.add_num_seqs(seq_group.request_id, num_new_seqs)

    # Queue requests that couldn't be scheduled.
    waiting_queue.extendleft(leftover_waiting_sequences)
    if len(seq_groups) > 0:
        self.prev_prompt = True

    return SchedulerPrefillOutputs(
        seq_groups=seq_groups,
        ignored_seq_groups=ignored_seq_groups,
        num_lookahead_slots=self._get_num_lookahead_slots(
            is_prefill=True, enable_chunking=enable_chunking),
    )

def patched_get_num_new_uncached_and_cached_tokens(
    self,
    seq_group: SequenceGroup,
    status: SequenceStatus,
    enable_chunking: bool,
    budget: SchedulingBudget,
    partial_prefill_metadata: Optional[PartialPrefillMetadata] = None,
) -> Tuple[int, int]:
    """
    Returns the number of new uncached and cached tokens to schedule for a
    given sequence group that's in a given `status`.

    The API could chunk the number of tokens to compute based on `budget`
    if `enable_chunking` is True. If a sequence group has multiple
    sequences (e.g., running beam search), it means it is in decoding
    phase, so chunking doesn't happen.

    Returns (0, 0) if the new token cannot be computed due to token budget.

    The cached tokens's blocks are already computed, and the attention
    backend will reuse the cached blocks rather than recomputing them. So
    the scheduler could schedule these cached tokens "for free".

    Args:
        seq_group: The sequence group to get the number of new tokens to
            schedule.
        status: The status of the sequences to get the number of new tokens
            to schedule.
        enable_chunking: Whether to chunk the number of tokens to compute.
        budget: The budget to chunk the number of tokens to compute.
        partial_prefill_metadata: information about the partial prefills
            that are currently running


    Returns:
        A tuple of two ints. The first int is the number of new uncached
        tokens to schedule. The second int is the number of cached tokens.
        If no more new tokens can be scheduled, returns (0, 0).
    """
    num_cached_new_tokens = 0
    num_uncached_new_tokens = 0

    seqs = seq_group.get_seqs(status=status)
    # Compute the number of new uncached and cached tokens for
    # each sequence.
    for seq in seqs:
        if not seq.is_prefill():
            # Decode sequences should always just have 1 uncached token
            # TODO(rickyx): Actually is this still correct for multi-step?
            num_uncached_new_tokens += 1
            continue

        num_computed_tokens_seq = seq.get_num_computed_tokens()
        all_num_new_tokens_seq = seq.get_len() - num_computed_tokens_seq
        if not self.cache_config.enable_prefix_caching:
            # If prefix caching is not enabled, all new tokens are uncached.
            num_uncached_new_tokens += all_num_new_tokens_seq
            continue

        # NOTE: the cache token might be currently in a block that's in an
        # evictor meaning that it's not yet allocated. However, we don't
        # exclude such tokens in the cache count because it will be
        # guaranteed to be allocated later if the sequence can be allocated.
        num_cached_tokens_seq = self.block_manager.get_num_cached_tokens(
            seq)

        # Sanity check.
        if num_cached_tokens_seq < num_computed_tokens_seq:
            # This should only happen with chunked prefill, and
            # the seq is still in prefill. The `num_cached_tokens_seq`
            # is the value we calculated on scheduling the first prefill.
            # For subsequent continuous prefill steps, we cached the
            # number of cache tokens for the sequence so the cached token
            # count could be less than the number of computed tokens.
            # See comments on `ComputedBlocksTracker` for more details.
            assert (
                seq.is_prefill() and seq.status == SequenceStatus.RUNNING
                and self.scheduler_config.chunked_prefill_enabled
            ), ("Number of cached tokens should not be less than the "
                "number of computed tokens for a sequence that's still "
                f"in prefill. But there are {num_cached_tokens_seq} cached "
                f"tokens and {num_computed_tokens_seq} computed tokens "
                f"for sequence {seq.seq_id}.")

        num_cached_new_tokens_seq = max(
            0, num_cached_tokens_seq - num_computed_tokens_seq)
        num_uncached_new_tokens_seq = (all_num_new_tokens_seq -
                                        num_cached_new_tokens_seq)

        num_uncached_new_tokens += num_uncached_new_tokens_seq
        num_cached_new_tokens += num_cached_new_tokens_seq

    if num_uncached_new_tokens == 0 and num_cached_new_tokens > 0:
        # For a fully cached hit sequence, we actually need to recompute the
        # last token. So we need at least 1 uncached token to schedule.
        # See ModelRunner._compute_for_prefix_cache_hit for more details.
        num_uncached_new_tokens = 1
        num_cached_new_tokens -= 1

    if enable_chunking and len(seqs) == 1:
        # Chunk if a running request cannot fit in the given budget.
        # If number of seq > 1, it means it is doing beam search
        # in a decode phase. Do not chunk.
        if self.enable_adaptive_chunked_prefill and seq_group.chunk_index < len(seq_group.chunk_sizes):
            if budget.reminding_num_prefill_seqs > 0:
                num_uncached_new_tokens = seq_group.get_next_chunk_size()
            else:
                num_uncached_new_tokens = 0
        else:
            num_uncached_new_tokens = self._chunk_new_tokens_to_schedule(
                self.scheduler_config,
                self.cache_config,
                budget,
                self._get_prompt_limit(seq_group),
                num_uncached_new_tokens,
                self.partial_prefill_budget_lookup_list,
                partial_prefill_metadata,
            )

    return num_uncached_new_tokens, num_cached_new_tokens

def apply_scheduler_patch():
    if 'ADAPTIVE_CHUNK' in os.environ and os.environ['ADAPTIVE_CHUNK'] == '1':
        SchedulingBudget.reminding_num_prefill_seqs = 1
        SchedulingBudget.can_schedule = patched_can_schedule
        SchedulingBudget.subtract_reminding_num_prefill_seqs = subtract_reminding_num_prefill_seqs
        Scheduler.enable_adaptive_chunked_prefill = True
        Scheduler._schedule_running = patched_schedule_running
        Scheduler._schedule_prefills = patched_schedule_prefills
        Scheduler._get_num_new_uncached_and_cached_tokens = patched_get_num_new_uncached_and_cached_tokens
