"""Real HuggingFace PagedAttention Live Serving Runtime for `/v1/chat/completions` & `/v1/agent/run`.

Wires Kestrel's genuine core runtime pieces end-to-end without synthetic shortcuts:
1. **True Continuous Batching (`_BatchStepLoop`)**: Concurrent HTTP chat, SSE streaming, and
   multi-branch agent turns are dynamically batched into real ``KestrelPagedQwenEngine.decode_batch()``
   calls — no coarse lock serializing entire generations.
2. **True Token-by-Token SSE Streaming**: Each decoded token is pushed immediately to the caller's
   ``asyncio.Queue`` as soon as its decode step finishes.
3. **Single-Source-of-Truth ``KVLeaseManager`` Cost Decisions**: Agent tool pauses call
   ``evaluate_lease_costs()`` (exact same 3-way cost model as the simulator) to choose
   ``PIN_HBM`` vs non-blocking ``OFFLOAD_AND_PREFETCH`` (reclaimed via ``cuda_event.query()``,
   never stalling on ``synchronize=True``) vs ``EVICT_AND_RECOMPUTE``, with early-tool-return cancel.
4. **Physical CoW ``fork_sequence()`` for Parallel DAG & Best-of-N Verifier Pruning**: Shares
   physical HBM prefix blocks across branches and reclaims pruned branches' slots immediately.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from kestrel.agent.dag_runtime import LiveAgentRunResult, LiveStepRecord
from kestrel.agent.tools import ToolCallResult, ToolRegistry, build_default_tool_registry
from kestrel.agent.verifier import HeuristicStepVerifier, SpeculativeBranchPruner
from kestrel.config import (
    HardwareProfile,
    LeasePolicyConfig,
    LeasePolicyMode,
    RouterConfig,
    RoutingStrategy,
)
from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import HFTokenizerAdapter, TokenizerProtocol
from kestrel.engine.hardware_profile import get_hardware_profile
from kestrel.engine.paged_qwen import KestrelOOMError, KestrelPagedQwenEngine, PagedGenerationResult
from kestrel.kv.lease_manager import LeaseAction, evaluate_lease_costs
from kestrel.kv.tool_latency import ToolLatencyEstimator
from kestrel.router.prefix_router import PrefixAffinityRouter, WorkerDirectoryEntry
from kestrel.telemetry.metrics import MetricsRegistry
from kestrel.telemetry.tracer import SpanKind, TraceCollector


@dataclass
class _LiveGenRequest:
    """In-flight generation task scheduled by the continuous-batching GPU loop."""

    seq_id: str
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float
    continue_existing: bool
    keep_sequence_alive: bool
    use_prefix_cache: bool
    decoder: ConstrainedDecoder | None
    enable_jump_forward: bool
    stop_token_ids: set[int]
    done_future: asyncio.Future[PagedGenerationResult]
    token_queue: asyncio.Queue[str | None] | None = None

    # Dynamic decode state updated inside the batching loop
    prefilled: bool = False
    submitted_wall_s: float = field(default_factory=time.perf_counter)
    prefill_done_wall_s: float = 0.0
    dfa_state: int = 0
    cur_logits: torch.Tensor | None = None
    pending_decode_token: int | None = None
    generated_ids: list[int] = field(default_factory=list)
    forward_calls: int = 0
    jf_events: int = 0
    jf_tokens: int = 0
    prefix_hit_blocks: int = 0
    finished: bool = False


class LiveHFPagedRuntime:
    """Single-GPU real HuggingFace PagedAttention runtime with continuous batching & KV leasing."""

    def __init__(
        self,
        engine: KestrelPagedQwenEngine,
        tokenizer: TokenizerProtocol,
        *,
        model_id: str,
        tool_registry: ToolRegistry | None = None,
        simulated_io_scale: float = 0.25,
        hf_raw_tokenizer: Any | None = None,
        hardware_profile: HardwareProfile | None = None,
        lease_config: LeasePolicyConfig | None = None,
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.hf_raw_tokenizer = hf_raw_tokenizer
        self.model_id = model_id
        self.tools = tool_registry or build_default_tool_registry(
            simulated_io_scale=simulated_io_scale
        )
        self.hardware_profile = hardware_profile or get_hardware_profile("colab-t4-qwen7b")
        self.lease_config = lease_config or LeasePolicyConfig(mode=LeasePolicyMode.KESTREL)
        self.latency_estimator = ToolLatencyEstimator()
        for t in self.tools.list_tools():
            self.latency_estimator.seed_prior(t.name, t.expected_rtt_ms * max(simulated_io_scale, 0.05))
        self.verifier = HeuristicStepVerifier()
        self.pruner = SpeculativeBranchPruner(score_margin=0.05, min_steps=1, min_survivors=1)

        self.tracer = TraceCollector()
        self.metrics = MetricsRegistry()
        self._origin_wall_s = time.perf_counter()

        # Thread lock protecting GPU engine mutations inside each short batched step
        self._engine_thread_lock = threading.Lock()
        self._pending_prefills: deque[_LiveGenRequest] = deque()
        self._active_decodes: list[_LiveGenRequest] = []
        self._control_ops: deque[tuple[Callable[[], Any], asyncio.Future[Any]]] = deque()
        self._scheduler_task: asyncio.Task[None] | None = None
        self._scheduler_loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None

        # Continuous-batching runtime telemetry
        self.total_decode_batches = 0
        self.max_decode_batch_size = 0
        self.total_batched_decode_tokens = 0
        self.lease_decisions_count: dict[str, int] = {a.value: 0 for a in LeaseAction}
        self.early_offload_cancels = 0
        self.async_offloads_reclaimed = 0

        self._agent_tool_schema = self._build_agent_decision_schema()
        self._agent_decoder: ConstrainedDecoder | None = None
        self._schema_decoders: dict[str, ConstrainedDecoder] = {}

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        num_hbm_blocks: int = 512,
        num_host_blocks: int = 2048,
        block_size: int = 16,
        device: str = "auto",
        dtype: str = "auto",
        simulated_io_scale: float = 0.25,
        enable_cuda_graphs: bool = False,
    ) -> LiveHFPagedRuntime:
        engine, hf_tok = KestrelPagedQwenEngine.from_pretrained(
            model_id,
            num_hbm_blocks=num_hbm_blocks,
            num_host_blocks=num_host_blocks,
            block_size=block_size,
            device=device,
            dtype=dtype,
            enable_cuda_graphs=enable_cuda_graphs,
        )
        adapter = HFTokenizerAdapter(hf_tok)
        return cls(
            engine,
            adapter,
            model_id=model_id,
            simulated_io_scale=simulated_io_scale,
            hf_raw_tokenizer=hf_tok,
        )

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._origin_wall_s) * 1000.0

    def _build_agent_decision_schema(self) -> dict[str, Any]:
        names = sorted(t.name for t in self.tools.list_tools()) + ["finish"]
        return {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": names},
                "arguments": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "maxLength": 36},
                        "timeout_ms": {"type": "integer"},
                    },
                    "required": ["query", "timeout_ms"],
                },
            },
            "required": ["tool", "arguments"],
        }

    def _get_agent_decoder(self) -> ConstrainedDecoder:
        if self._agent_decoder is None:
            self._agent_decoder = ConstrainedDecoder(self._agent_tool_schema, self.tokenizer)
        return self._agent_decoder

    def _get_schema_decoder(self, schema: dict[str, Any]) -> ConstrainedDecoder:
        key = json.dumps(schema, sort_keys=True)
        dec = self._schema_decoders.get(key)
        if dec is None:
            dec = ConstrainedDecoder(schema, self.tokenizer)
            self._schema_decoders[key] = dec
        return dec

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        if self.hf_raw_tokenizer is not None and hasattr(
            self.hf_raw_tokenizer, "apply_chat_template"
        ):
            try:
                return str(
                    self.hf_raw_tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            except (TypeError, ValueError, RuntimeError):
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

    # ------------------------------------------------------------------
    # True Asynchronous Continuous-Batching GPU Coordinator
    # ------------------------------------------------------------------
    def _ensure_scheduler_running(self) -> None:
        loop = asyncio.get_running_loop()
        if (
            self._scheduler_task is None
            or self._scheduler_task.done()
            or self._scheduler_loop is not loop
        ):
            self._scheduler_loop = loop
            self._wake_event = asyncio.Event()
            self._scheduler_task = loop.create_task(self._scheduler_loop_coro())
        assert self._wake_event is not None
        self._wake_event.set()

    async def _run_control_op(self, fn: Callable[[], Any]) -> Any:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._control_ops.append((fn, fut))
        self._ensure_scheduler_running()
        return await fut

    async def _submit_generation(
        self,
        *,
        seq_id: str,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
        decoder: ConstrainedDecoder | None = None,
        enable_jump_forward: bool = True,
        continue_existing: bool = False,
        keep_sequence_alive: bool = False,
        use_prefix_cache: bool = True,
        token_queue: asyncio.Queue[str | None] | None = None,
    ) -> PagedGenerationResult:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[PagedGenerationResult] = loop.create_future()
        resolved_dec = decoder
        if resolved_dec is None and json_schema is not None:
            resolved_dec = self._get_schema_decoder(json_schema)
        req = _LiveGenRequest(
            seq_id=seq_id,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            continue_existing=continue_existing,
            keep_sequence_alive=keep_sequence_alive,
            use_prefix_cache=use_prefix_cache,
            decoder=resolved_dec,
            enable_jump_forward=enable_jump_forward,
            stop_token_ids={self.tokenizer.eos_token_id},
            done_future=fut,
            token_queue=token_queue,
            dfa_state=resolved_dec.dfa.start_state if resolved_dec is not None else 0,
        )
        self._pending_prefills.append(req)
        self._ensure_scheduler_running()
        return await fut

    def _emit_tokens_to_queue(self, req: _LiveGenRequest, token_ids: list[int]) -> None:
        if req.token_queue is None:
            return
        for tid in token_ids:
            req.token_queue.put_nowait(self.tokenizer.id_to_piece(tid))

    def _finish_request(self, req: _LiveGenRequest, *, error: BaseException | None = None) -> None:
        req.finished = True
        if not req.keep_sequence_alive:
            self.engine.release_sequence(req.seq_id)
        if error is not None:
            if req.token_queue is not None:
                req.token_queue.put_nowait(None)
            if not req.done_future.done():
                req.done_future.set_exception(error)
            return

        now_s = time.perf_counter()
        wall_ms = (now_s - req.submitted_wall_s) * 1000.0
        prefill_ms = max(0.0, (req.prefill_done_wall_s - req.submitted_wall_s) * 1000.0)
        decode_ms = max(0.0, (now_s - req.prefill_done_wall_s) * 1000.0)
        total_toks = len(req.generated_ids)
        decode_calls = max(0, req.forward_calls - 1)
        red_pct = (1.0 - decode_calls / max(total_toks, 1)) * 100.0 if req.decoder is not None else 0.0
        result = PagedGenerationResult(
            output_text=self.tokenizer.decode(req.generated_ids),
            output_token_ids=list(req.generated_ids),
            total_tokens=total_toks,
            model_forward_calls=req.forward_calls,
            jump_forward_events=req.jf_events,
            jump_forward_tokens=req.jf_tokens,
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            wall_ms=round(wall_ms, 3),
            step_reduction_pct=round(max(0.0, red_pct), 2),
            used_triton=self.engine.use_triton,
            prefix_hit_blocks=req.prefix_hit_blocks,
        )
        if req.token_queue is not None:
            req.token_queue.put_nowait(None)
        if not req.done_future.done():
            req.done_future.set_result(result)

    def _advance_post_logits(self, req: _LiveGenRequest) -> None:
        """Select next token (or Jump-Forward span) from ``req.cur_logits`` on device."""
        assert req.cur_logits is not None
        if len(req.generated_ids) >= req.max_new_tokens:
            self._finish_request(req)
            return

        dec = req.decoder
        if dec is not None:
            # First advance any deterministic singular-chain Jump-Forward spans
            if req.enable_jump_forward:
                jf = dec.try_jump_forward(req.dfa_state)
                if jf.jumped and jf.forced_token_ids:
                    req.generated_ids.extend(jf.forced_token_ids)
                    self._emit_tokens_to_queue(req, jf.forced_token_ids)
                    req.dfa_state = jf.new_state
                    req.jf_events += 1
                    req.jf_tokens += len(jf.forced_token_ids)
                    logits_t = self.engine.append_and_prefill(req.seq_id, jf.forced_token_ids)
                    req.forward_calls += 1
                    req.cur_logits = logits_t[-1]
                    if dec.dfa.is_accepting(req.dfa_state) and not dec.dfa.transitions.get(req.dfa_state):
                        self._finish_request(req)
                        return
                    self._advance_post_logits(req)
                    return

            if dec.dfa.is_accepting(req.dfa_state) and not dec.dfa.transitions.get(req.dfa_state):
                self._finish_request(req)
                return

            next_tid = dec.select_next_token_torch(req.cur_logits, req.dfa_state)
            if next_tid is None or next_tid == self.tokenizer.eos_token_id:
                self._finish_request(req)
                return
            piece = self.tokenizer.id_to_piece(next_tid)
            nxt_state = dec.dfa.step_string(req.dfa_state, piece)
            if nxt_state is None:
                self._finish_request(req)
                return
            req.generated_ids.append(next_tid)
            self._emit_tokens_to_queue(req, [next_tid])
            req.dfa_state = nxt_state
            req.pending_decode_token = next_tid
            if dec.dfa.is_accepting(req.dfa_state) and not dec.dfa.transitions.get(req.dfa_state):
                # Commit final token into paged KV so multi-turn agent loops retain exact context
                self.engine.decode_step(req.seq_id, next_tid)
                req.forward_calls += 1
                self._finish_request(req)
                return
            if len(req.generated_ids) >= req.max_new_tokens:
                self.engine.decode_step(req.seq_id, next_tid)
                req.forward_calls += 1
                self._finish_request(req)
            return

        # Free-form generation path
        logits_f = req.cur_logits.float()
        if req.temperature <= 1e-5:
            next_tid = int(torch.argmax(logits_f).item())
        else:
            probs = torch.softmax(logits_f / req.temperature, dim=-1)
            next_tid = int(torch.multinomial(probs, num_samples=1).item())
        if next_tid in req.stop_token_ids:
            self._finish_request(req)
            return
        req.generated_ids.append(next_tid)
        self._emit_tokens_to_queue(req, [next_tid])
        if len(req.generated_ids) >= req.max_new_tokens:
            self._finish_request(req)
            return
        req.pending_decode_token = next_tid

    def _estimate_needed_hbm_blocks(self, req: _LiveGenRequest) -> int:
        """Exact upper-bound HBM blocks needed for ``req`` (prefill + full max_new_tokens decode)."""
        bs = self.engine.block_size
        st = self.engine.get_sequence(req.seq_id)
        if req.continue_existing and st is not None:
            cur_len = st.context_len
            cur_hbm = len(st.hbm_block_table)
            target_len = cur_len + len(req.prompt_ids) + req.max_new_tokens
            target_blks = (target_len + bs - 1) // bs
            if st.tier == "host_pinned":
                # Needs fresh HBM slots for its offloaded private suffix + growth blocks
                return len(st.host_block_table) + max(0, target_blks - (cur_hbm + len(st.host_block_table)))
            if st.tier == "evicted":
                return target_blks
            return max(0, target_blks - cur_hbm)
        # Fresh sequence (account conservatively for miss blocks + decode growth)
        total_len = len(req.prompt_ids) + req.max_new_tokens
        total_blks = (total_len + bs - 1) // bs
        if req.use_prefix_cache and self.engine.enable_prefix_cache:
            matched_slots, _ = self.engine._match_prefix_blocks(req.prompt_ids)
            return max(1, total_blks - len(matched_slots))
        return total_blks

    def _reserved_decode_headroom_blocks(self) -> int:
        """Blocks reserved so currently active decode sequences never OOM crossing a block boundary."""
        bs = self.engine.block_size
        reserved = 0
        for r in self._active_decodes:
            if r.finished:
                continue
            st = self.engine.get_sequence(r.seq_id)
            if st is None:
                continue
            rem_toks = max(0, r.max_new_tokens - len(r.generated_ids))
            target_blks = (st.context_len + rem_toks + bs - 1) // bs
            reserved += max(0, target_blks - len(st.hbm_block_table))
        return reserved

    def _run_one_engine_step_sync(self) -> bool:
        """Execute ONE non-blocking poll + control ops + headroom-guarded prefill + batched decode step."""
        did_work = False
        with self._engine_thread_lock:
            # 1. Non-blocking CUDA event poll to reclaim completed D2H HBM slots (zero sync stall!)
            reclaimed = self.engine.poll_background_transfers()
            if reclaimed["freed_hbm_blocks"] > 0:
                self.async_offloads_reclaimed += reclaimed["freed_hbm_blocks"]
                did_work = True

            # 2. Drain queued control operations (offload, prefetch, fork, release, evict)
            while self._control_ops:
                fn, fut = self._control_ops.popleft()
                did_work = True
                try:
                    res = fn()
                    if not fut.done():
                        fut.set_result(res)
                except BaseException as exc:  # noqa: BLE001
                    if not fut.done():
                        fut.set_exception(exc)

            # 3. Admit ready prefills / resumes with strict admission headroom reservation.
            #    Prioritize `continue_existing` resumes (already holding HBM blocks) ahead of
            #    cold prefills to prevent Banker's-algorithm deadlock under tight HBM budgets!
            if len(self._pending_prefills) > 1:
                ordered = sorted(self._pending_prefills, key=lambda r: 0 if r.continue_existing else 1)
                self._pending_prefills = deque(ordered)
            deferred: list[_LiveGenRequest] = []
            while self._pending_prefills:
                req = self._pending_prefills.popleft()
                needed_blks = self._estimate_needed_hbm_blocks(req)
                reserved_blks = self._reserved_decode_headroom_blocks()
                avail_blks = self.engine.allocatable_hbm_blocks
                has_other_work = bool(self._active_decodes) or any(
                    s.tier in ("offloading", "hbm_active", "prefetching") and s.seq_id != req.seq_id
                    for s in self.engine._sequences.values()
                )
                if avail_blks < needed_blks + reserved_blks and has_other_work:
                    deferred.append(req)
                    continue
                did_work = True
                try:
                    if req.continue_existing and self.engine.get_sequence(req.seq_id) is not None:
                        logits_t = self.engine.append_and_prefill(req.seq_id, req.prompt_ids)
                    else:
                        logits_t = self.engine.prefill_sequence(
                            req.seq_id, req.prompt_ids, use_prefix_cache=req.use_prefix_cache
                        )
                    req.prefilled = True
                    req.prefill_done_wall_s = time.perf_counter()
                    req.forward_calls += 1
                    st = self.engine.get_sequence(req.seq_id)
                    req.prefix_hit_blocks = st.last_prefix_hit_blocks if st is not None else 0
                    req.cur_logits = logits_t[-1]
                    self._advance_post_logits(req)
                    if not req.finished:
                        self._active_decodes.append(req)
                except KestrelOOMError as exc:
                    if has_other_work:
                        deferred.append(req)
                    else:
                        self._finish_request(req, error=exc)
                except BaseException as exc:  # noqa: BLE001
                    self._finish_request(req, error=exc)
            for req in reversed(deferred):
                self._pending_prefills.appendleft(req)

            # 4. Execute ONE TRUE CONTINUOUS-BATCHING DECODE STEP across all active sequences!
            ready = [r for r in self._active_decodes if not r.finished and r.pending_decode_token is not None]
            if ready:
                did_work = True
                batch_sids = [r.seq_id for r in ready]
                batch_tids = [int(r.pending_decode_token) for r in ready]  # type: ignore[arg-type]
                for r in ready:
                    r.pending_decode_token = None
                try:
                    batch_logits = self.engine.decode_batch(batch_sids, batch_tids)
                    bsz = len(ready)
                    self.total_decode_batches += 1
                    self.max_decode_batch_size = max(self.max_decode_batch_size, bsz)
                    self.total_batched_decode_tokens += bsz
                    for idx, req in enumerate(ready):
                        req.forward_calls += 1
                        req.cur_logits = batch_logits[idx]
                        self._advance_post_logits(req)
                except KestrelOOMError as exc:
                    # Release the newest sequence to relieve pressure and report OOM cleanly
                    victim = ready[-1]
                    self._finish_request(victim, error=exc)
                except BaseException as exc:  # noqa: BLE001
                    for req in ready:
                        self._finish_request(req, error=exc)

            self._active_decodes = [r for r in self._active_decodes if not r.finished]
        return did_work

    async def _scheduler_loop_coro(self) -> None:
        assert self._wake_event is not None
        while True:
            has_bg_dma = any(s.tier == "offloading" for s in self.engine._sequences.values()) or bool(
                self.engine._orphaned_d2h
            )
            if (
                not self._pending_prefills
                and not self._active_decodes
                and not self._control_ops
                and not has_bg_dma
            ):
                self._wake_event.clear()
                await self._wake_event.wait()
                continue

            try:
                await asyncio.to_thread(self._run_one_engine_step_sync)
            except RuntimeError:
                # Event loop / executor shutting down cleanly
                return
            # Yield cleanly to event loop so concurrent HTTP / SSE / tool coroutines interleave!
            await asyncio.sleep(0.001 if (not self._active_decodes and (has_bg_dma or self._pending_prefills)) else 0)

    # ------------------------------------------------------------------
    # OpenAI-Compatible Sync & True Token-by-Token SSE Endpoints
    # ------------------------------------------------------------------
    async def chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
        enable_jump_forward: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Run genuine PagedAttention inference through the continuous-batching scheduler."""
        seq_id = session_id or f"chat-{uuid.uuid4().hex[:8]}"
        prompt_text = self.format_messages(messages)
        prompt_ids = self.tokenizer.encode(prompt_text) or [1]
        t0 = self._now_ms()

        gen = await self._submit_generation(
            seq_id=seq_id,
            prompt_ids=prompt_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            json_schema=json_schema,
            enable_jump_forward=enable_jump_forward,
        )

        t1 = self._now_ms()
        self.metrics.observe("ttft_ms", gen.prefill_ms)
        self.metrics.inc("turns_completed", 1.0)
        if gen.jump_forward_tokens > 0:
            self.metrics.inc("jump_forward_tokens_skipped", float(gen.jump_forward_tokens))
            self.metrics.inc("jump_forward_steps_saved", float(gen.jump_forward_tokens))

        self.tracer.record_event(
            trace_id=f"tr-{seq_id}",
            job_id=seq_id,
            seq_id=seq_id,
            worker_id="gpu-0",
            kind=SpanKind.PREFILL,
            start_ms=t0,
            end_ms=t0 + max(0.5, gen.prefill_ms),
            metadata={
                "prompt_tokens": len(prompt_ids),
                "prefix_hit_blocks": gen.prefix_hit_blocks,
                "used_triton": gen.used_triton,
            },
        )
        self.tracer.record_event(
            trace_id=f"tr-{seq_id}",
            job_id=seq_id,
            seq_id=seq_id,
            worker_id="gpu-0",
            kind=SpanKind.DECODE,
            start_ms=t0 + max(0.5, gen.prefill_ms),
            end_ms=max(t0 + gen.prefill_ms + 0.5, t1),
            metadata={
                "completion_tokens": gen.total_tokens,
                "forward_calls": gen.model_forward_calls,
                "jump_forward_tokens": gen.jump_forward_tokens,
            },
        )

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "execution_mode": "hf_paged_runtime",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": gen.output_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": gen.total_tokens,
                "total_tokens": len(prompt_ids) + gen.total_tokens,
            },
            "kestrel": {
                "execution_mode": "hf_paged_runtime",
                "worker_id": "gpu-0",
                "device": str(self.engine.device),
                "used_triton": gen.used_triton,
                "prefill_ms": gen.prefill_ms,
                "decode_ms": gen.decode_ms,
                "wall_ms": gen.wall_ms,
                "prefix_hit_blocks": gen.prefix_hit_blocks,
                "model_forward_calls": gen.model_forward_calls,
                "jump_forward_events": gen.jump_forward_events,
                "jump_forward_steps_saved": gen.jump_forward_tokens,
                "max_decode_batch_size": self.max_decode_batch_size,
                "hbm_used_blocks": self.engine.active_hbm_blocks,
                "hbm_capacity": self.engine.offloader.num_hbm_blocks,
            },
        }

    async def stream_chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
        enable_jump_forward: bool = True,
        session_id: str | None = None,
    ) -> AsyncIterator[str]:
        """True token-by-token SSE streaming emitted live as each decode_batch step completes."""
        seq_id = session_id or f"stream-{uuid.uuid4().hex[:8]}"
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        prompt_text = self.format_messages(messages)
        prompt_ids = self.tokenizer.encode(prompt_text) or [1]
        token_queue: asyncio.Queue[str | None] = asyncio.Queue()

        gen_task = asyncio.create_task(
            self._submit_generation(
                seq_id=seq_id,
                prompt_ids=prompt_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                json_schema=json_schema,
                enable_jump_forward=enable_jump_forward,
                token_queue=token_queue,
            )
        )

        while True:
            piece = await token_queue.get()
            if piece is None:
                break
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model_id,
                "execution_mode": "hf_paged_runtime",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

        gen = await gen_task
        final_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.model_id,
            "execution_mode": "hf_paged_runtime",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "kestrel": {
                "execution_mode": "hf_paged_runtime",
                "used_triton": gen.used_triton,
                "prefill_ms": gen.prefill_ms,
                "wall_ms": gen.wall_ms,
                "prefix_hit_blocks": gen.prefix_hit_blocks,
                "jump_forward_steps_saved": gen.jump_forward_tokens,
                "max_decode_batch_size": self.max_decode_batch_size,
            },
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    # ------------------------------------------------------------------
    # Tool-Pause KV Lease Execution (Single-Source-of-Truth Cost Model)
    # ------------------------------------------------------------------
    async def _execute_tool_with_kv_lease(
        self,
        *,
        job_id: str,
        trace_id: str,
        seq_id: str,
        turn_idx: int,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> tuple[ToolCallResult, dict[str, Any], int]:
        """Apply real ``evaluate_lease_costs`` at tool pause, run async tool, and restore KV."""
        t_pause = self._now_ms()

        def _decide_and_apply_pause() -> tuple[LeaseAction, dict[str, Any], float | None, int]:
            st = self.engine.get_sequence(seq_id)
            if st is None:
                return LeaseAction.PIN_HBM, {"action": "pin_hbm", "reason": "no_state"}, None, 0
            shared_n = self.engine._count_shared_prefix_blocks(st)
            priv_blocks = max(0, len(st.hbm_block_table) - shared_n)
            rho = self.engine.active_hbm_blocks / max(self.engine.offloader.num_hbm_blocks, 1)
            (
                action,
                j_pin,
                j_offload,
                j_evict,
                expected_rtt_ms,
                dma_ms,
                recompute_ms,
                trigger_offset_ms,
            ) = evaluate_lease_costs(
                hardware=self.hardware_profile,
                config=self.lease_config,
                latency=self.latency_estimator,
                tool_name=tool_name,
                private_blocks=priv_blocks,
                total_context_tokens=st.context_len,
                hbm_pressure=rho,
                block_size=self.engine.block_size,
                hbm_capacity=self.engine.offloader.num_hbm_blocks,
                host_capacity=self.engine.offloader.num_host_blocks,
            )
            self.lease_decisions_count[action.value] = self.lease_decisions_count.get(action.value, 0) + 1
            if action in (LeaseAction.OFFLOAD_AND_PREFETCH, LeaseAction.OFFLOAD_REACTIVE) and priv_blocks > 0:
                # Non-blocking async D2H! Scheduler loop reaps HBM slots via cuda_event.query()
                self.engine.offload_sequence_async(seq_id, keep_shared_prefix=True)
            elif action == LeaseAction.EVICT_AND_RECOMPUTE and priv_blocks > 0:
                self.engine.evict_sequence_hbm(seq_id)

            info = {
                "action": action.value,
                "expected_rtt_ms": round(expected_rtt_ms, 2),
                "hbm_pressure": round(rho, 3),
                "dma_ms": round(dma_ms, 2),
                "recompute_ms": round(recompute_ms, 2),
                "shared_pinned_blocks": shared_n,
                "private_blocks": priv_blocks,
                "costs": {
                    "pin": round(j_pin, 2),
                    "offload": round(j_offload, 2) if j_offload != float("inf") else None,
                    "evict": round(j_evict, 2),
                },
            }
            return action, info, trigger_offset_ms, priv_blocks

        action, lease_info, trigger_offset_ms, priv_blocks = await self._run_control_op(
            _decide_and_apply_pause
        )

        # Schedule predictive H2D prefetch when cost model chose OFFLOAD_AND_PREFETCH
        prefetch_fired = False
        t_pf_start = t_pause
        pf_task: asyncio.Task[None] | None = None
        if action == LeaseAction.OFFLOAD_AND_PREFETCH and trigger_offset_ms is not None:

            async def _prefetch_timer(delay_s: float = max(0.0, trigger_offset_ms / 1000.0)) -> None:
                nonlocal prefetch_fired, t_pf_start
                await asyncio.sleep(delay_s)

                def _issue_pf() -> bool:
                    st = self.engine.get_sequence(seq_id)
                    if st is not None and st.tier == "host_pinned":
                        reserved = self._reserved_decode_headroom_blocks()
                        if self.engine.allocatable_hbm_blocks >= len(st.host_block_table) + reserved + 2:
                            self.engine.prefetch_sequence_async(seq_id)
                            return True
                    return False

                if await self._run_control_op(_issue_pf):
                    t_pf_start = self._now_ms()
                    prefetch_fired = True

            pf_task = asyncio.create_task(_prefetch_timer())

        tool_res: ToolCallResult = await self.tools.execute(tool_name, tool_args)
        if pf_task is not None and not pf_task.done():
            pf_task.cancel()
            try:
                await pf_task
            except asyncio.CancelledError:
                pass

        # Restore KV residency on GPU (handling early-return cancel, predictive hit, or reactive reload)
        def _resume_kv() -> tuple[bool, int, int]:
            st = self.engine.get_sequence(seq_id)
            if st is None:
                return False, 0, 0
            if st.tier == "offloading":
                cancelled = self.engine.cancel_offload_and_resume(seq_id)
                if cancelled:
                    self.early_offload_cancels += 1
                return cancelled, 0, 0
            if st.tier == "host_pinned":
                self.engine.prefetch_sequence_async(seq_id)
                self.engine.wait_prefetch_on_compute_stream(seq_id)
                return False, priv_blocks, 0
            if st.tier == "prefetching":
                self.engine.wait_prefetch_on_compute_stream(seq_id)
                return False, priv_blocks, 0
            if st.tier == "evicted":
                return False, 0, priv_blocks
            return False, 0, 0

        early_cancelled, host_reloaded, recomputed = await self._run_control_op(_resume_kv)
        t_resume = self._now_ms()
        self.latency_estimator.observe(tool_name, tool_res.elapsed_ms)

        lease_info["predictive_prefetch_fired"] = prefetch_fired
        lease_info["early_offload_cancelled"] = early_cancelled
        lease_info["recompute_blocks"] = recomputed

        self.tracer.record_event(
            trace_id=trace_id,
            job_id=job_id,
            seq_id=seq_id,
            worker_id="gpu-0",
            kind=SpanKind.TOOL_WAIT,
            start_ms=t_pause,
            end_ms=t_resume,
            turn_index=turn_idx,
            metadata={
                "tool_name": tool_name,
                "ok": tool_res.ok,
                "lease_action": action.value,
                "predictive_prefetch": prefetch_fired,
                "early_cancel": early_cancelled,
            },
        )
        if host_reloaded > 0:
            self.tracer.record_event(
                trace_id=trace_id,
                job_id=job_id,
                seq_id=seq_id,
                worker_id="gpu-0",
                kind=SpanKind.KV_PREFETCH_DMA if prefetch_fired else SpanKind.KV_RELOAD_DMA,
                start_ms=t_pf_start,
                end_ms=max(t_pf_start + 0.2, t_resume),
                turn_index=turn_idx,
                metadata={"blocks": host_reloaded},
            )
        return tool_res, lease_info, host_reloaded

    # ------------------------------------------------------------------
    # Multi-Turn Agent Runtime: ReAct, Parallel CoW DAG, & Best-of-N Pruning
    # ------------------------------------------------------------------
    async def run_agent(
        self,
        prompt: str,
        *,
        mode: str = "react",
        num_branches: int = 3,
        max_turns: int = 2,
    ) -> LiveAgentRunResult:
        """Execute a real multi-turn model-driven Agent loop (react | parallel_dag | best_of_n/bon_pruned)."""
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        trace_id = f"tr-{uuid.uuid4().hex[:8]}"
        t0 = self._now_ms()

        tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in self.tools.list_tools())
        sys_msg = (
            "You are Kestrel, an AI infrastructure agent. Choose a tool in strict JSON format "
            "or select tool='finish' when ready to answer.\nAvailable tools:\n" + tool_desc
        )
        initial_text = self.format_messages(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
        )
        root_ids = self.tokenizer.encode(initial_text) or [1]
        decoder = self._get_agent_decoder()

        if mode in ("parallel_dag", "best_of_n", "bon_pruned") and num_branches > 1:
            return await self._run_multi_branch_agent(
                job_id=job_id,
                trace_id=trace_id,
                t0=t0,
                prompt=prompt,
                root_ids=root_ids,
                decoder=decoder,
                mode=mode,
                num_branches=num_branches,
            )

        # Standard multi-turn ReAct mode
        seq_id = f"{job_id}:main"
        next_input_ids = root_ids
        steps: list[LiveStepRecord] = []
        observations: list[str] = []
        total_jf = 0

        try:
            for turn_idx in range(max_turns):
                t_turn = self._now_ms()
                continue_existing = turn_idx > 0
                gen = await self._submit_generation(
                    seq_id=seq_id,
                    prompt_ids=next_input_ids,
                    max_new_tokens=64,
                    decoder=decoder,
                    enable_jump_forward=True,
                    continue_existing=continue_existing,
                    keep_sequence_alive=True,
                )
                total_jf += gen.jump_forward_tokens
                try:
                    parsed = json.loads(gen.output_text)
                except json.JSONDecodeError:
                    parsed = {"tool": "finish", "arguments": {}}
                tool_name = str(parsed.get("tool", "finish"))
                tool_args = dict(parsed.get("arguments", {}))

                st_now = self.engine.get_sequence(seq_id)
                held_blks = len(st_now.hbm_block_table) if st_now is not None else 0

                if tool_name == "finish" or self.tools.get(tool_name) is None:
                    steps.append(
                        LiveStepRecord(
                            turn_index=turn_idx,
                            branch_id="main",
                            worker_id="gpu-0",
                            routing={"selected_worker_id": "gpu-0", "strategy": "hf_paged_runtime"},
                            tool_call_json=gen.output_text,
                            jump_forward_steps_saved=gen.jump_forward_tokens,
                            total_decode_tokens=gen.total_tokens,
                            tool_result=None,
                            lease_decision={"action": "finished", "hbm_blocks": held_blks},
                            hbm_hit_blocks=gen.prefix_hit_blocks if not continue_existing else held_blks,
                            host_hit_blocks=0,
                            recompute_blocks=0,
                            turn_latency_ms=self._now_ms() - t_turn,
                        )
                    )
                    break

                tool_res, lease_info, host_reloaded = await self._execute_tool_with_kv_lease(
                    job_id=job_id,
                    trace_id=trace_id,
                    seq_id=seq_id,
                    turn_idx=turn_idx,
                    tool_name=tool_name,
                    tool_args=tool_args,
                )
                obs_str = tool_res.output if tool_res.ok else (tool_res.error or "tool_error")
                observations.append(f"{tool_name} -> {obs_str}")
                steps.append(
                    LiveStepRecord(
                        turn_index=turn_idx,
                        branch_id="main",
                        worker_id="gpu-0",
                        routing={"selected_worker_id": "gpu-0", "strategy": "hf_paged_runtime"},
                        tool_call_json=gen.output_text,
                        jump_forward_steps_saved=gen.jump_forward_tokens,
                        total_decode_tokens=gen.total_tokens,
                        tool_result={
                            "tool_name": tool_res.tool_name,
                            "ok": tool_res.ok,
                            "output": tool_res.output,
                            "error": tool_res.error,
                            "elapsed_ms": round(tool_res.elapsed_ms, 2),
                        },
                        lease_decision=lease_info,
                        hbm_hit_blocks=held_blks if continue_existing else gen.prefix_hit_blocks,
                        host_hit_blocks=host_reloaded,
                        recompute_blocks=int(lease_info.get("recompute_blocks", 0)),
                        turn_latency_ms=self._now_ms() - t_turn,
                    )
                )
                obs_prompt = f"\n[Tool:{tool_name}] {obs_str}\nassistant: "
                next_input_ids = self.tokenizer.encode(obs_prompt) or [1]

            t_final = self._now_ms()
            final_gen = await self._submit_generation(
                seq_id=seq_id,
                prompt_ids=next_input_ids,
                max_new_tokens=48,
                temperature=0.0,
                continue_existing=(self.engine.get_sequence(seq_id) is not None),
                keep_sequence_alive=False,
            )
            steps.append(
                LiveStepRecord(
                    turn_index=len(steps),
                    branch_id="main",
                    worker_id="gpu-0",
                    routing={"selected_worker_id": "gpu-0", "strategy": "hf_paged_runtime"},
                    tool_call_json=None,
                    jump_forward_steps_saved=0,
                    total_decode_tokens=final_gen.total_tokens,
                    tool_result=None,
                    lease_decision={"action": "final_synthesis"},
                    hbm_hit_blocks=final_gen.prefix_hit_blocks,
                    host_hit_blocks=0,
                    recompute_blocks=0,
                    turn_latency_ms=self._now_ms() - t_final,
                )
            )
            final_answer = final_gen.output_text.strip() or (
                f"Synthesized from {len(observations)} tool calls: " + "; ".join(observations)
            )
        finally:
            await self._run_control_op(lambda: self.engine.release_sequence(seq_id))

        wall_ms = self._now_ms() - t0
        self.metrics.observe("agent_jct_ms", wall_ms)
        self.metrics.inc("agent_jobs_completed", 1.0)
        return LiveAgentRunResult(
            job_id=job_id,
            trace_id=trace_id,
            mode=mode,
            prompt=prompt,
            final_answer=final_answer,
            total_wall_ms=wall_ms,
            steps=steps,
            pruned_branches=[],
            kv_blocks_reclaimed_by_pruning=0,
            total_jump_forward_steps_saved=total_jf,
        )

    async def _run_multi_branch_agent(
        self,
        *,
        job_id: str,
        trace_id: str,
        t0: float,
        prompt: str,
        root_ids: list[int],
        decoder: ConstrainedDecoder,
        mode: str,
        num_branches: int,
    ) -> LiveAgentRunResult:
        """Real physical CoW fork multi-branch execution (Parallel DAG & Best-of-N Verifier Pruning)."""
        root_seq = f"{job_id}:root"
        branch_sids = [f"{job_id}:b{i}" for i in range(num_branches)]
        steps: list[LiveStepRecord] = []
        pruned_branches: list[str] = []
        reclaimed_by_pruning = 0
        total_jf = 0

        try:
            # 1. Prefill shared prompt ONCE, then zero-copy CoW fork across all branches!
            def _prefill_and_fork() -> int:
                self.engine.prefill_sequence(root_seq, root_ids)
                for b_sid in branch_sids:
                    self.engine.fork_sequence(root_seq, b_sid)
                st_root = self.engine.get_sequence(root_seq)
                shared_blks = len(st_root.hbm_block_table) if st_root is not None else 0
                self.engine.release_sequence(root_seq)
                return shared_blks

            shared_prefix_blocks = await self._run_control_op(_prefill_and_fork)

            # 2. Run all branches concurrently through the true Continuous Batching decode_batch loop!
            branch_cues = [
                f"\n[Branch {i} focus: verify via distinct angle]\nassistant: "
                for i in range(num_branches)
            ]

            async def _run_one_branch(idx: int) -> tuple[str, LiveStepRecord, float, str]:
                b_sid = branch_sids[idx]
                b_id = f"b{idx}"
                t_b = self._now_ms()
                cue_ids = self.tokenizer.encode(branch_cues[idx]) or [1]
                gen = await self._submit_generation(
                    seq_id=b_sid,
                    prompt_ids=cue_ids,
                    max_new_tokens=48,
                    decoder=decoder,
                    enable_jump_forward=True,
                    continue_existing=True,
                    keep_sequence_alive=True,
                )
                try:
                    parsed = json.loads(gen.output_text)
                except json.JSONDecodeError:
                    parsed = {"tool": "finish", "arguments": {}}
                tool_name = str(parsed.get("tool", "finish"))
                tool_args = dict(parsed.get("arguments", {}))
                if tool_name == "finish" or self.tools.get(tool_name) is None:
                    # Ensure distinct tool execution for branch exploration when model picks finish early
                    available = self.tools.list_tools()
                    if available:
                        chosen = available[idx % len(available)]
                        tool_name = chosen.name
                        tool_args = {"query": prompt[:32], "timeout_ms": 1000}

                tool_res, lease_info, host_reloaded = await self._execute_tool_with_kv_lease(
                    job_id=job_id,
                    trace_id=trace_id,
                    seq_id=b_sid,
                    turn_idx=0,
                    tool_name=tool_name,
                    tool_args=tool_args,
                )
                obs_str = tool_res.output if tool_res.ok else (tool_res.error or "tool_error")
                score = self.verifier.score_step(
                    prompt=prompt, generated_text=gen.output_text, tool_ok=tool_res.ok
                )
                # Slight deterministic diversity tie-break based on observation richness
                score = min(1.0, score + min(0.08, len(obs_str) / 1000.0))
                rec = LiveStepRecord(
                    turn_index=0,
                    branch_id=b_id,
                    worker_id="gpu-0",
                    routing={"selected_worker_id": "gpu-0", "strategy": "hf_paged_cow_fork"},
                    tool_call_json=gen.output_text,
                    jump_forward_steps_saved=gen.jump_forward_tokens,
                    total_decode_tokens=gen.total_tokens,
                    tool_result={
                        "tool_name": tool_res.tool_name,
                        "ok": tool_res.ok,
                        "output": tool_res.output,
                        "error": tool_res.error,
                        "elapsed_ms": round(tool_res.elapsed_ms, 2),
                    },
                    lease_decision=lease_info,
                    hbm_hit_blocks=shared_prefix_blocks,
                    host_hit_blocks=host_reloaded,
                    recompute_blocks=int(lease_info.get("recompute_blocks", 0)),
                    turn_latency_ms=self._now_ms() - t_b,
                )
                return b_sid, rec, score, f"[{b_id}:{tool_name}] {obs_str}"

            branch_results = await asyncio.gather(*[_run_one_branch(i) for i in range(num_branches)])
            scores_map: dict[str, float] = {}
            obs_map: dict[str, str] = {}
            for b_sid, rec, score, obs in branch_results:
                steps.append(rec)
                total_jf += rec.jump_forward_steps_saved
                scores_map[b_sid] = score
                obs_map[b_sid] = obs

            # 3. For Best-of-N, prune dominated branches and IMMEDIATELY reclaim physical HBM slots!
            winner_sid = max(scores_map, key=lambda k: scores_map[k])
            if mode in ("best_of_n", "bon_pruned"):
                prune_dec = self.pruner.evaluate(job_id, scores_map, step_index=1)
                winner_sid = prune_dec.best_branch_id
                to_prune = prune_dec.pruned_branch_ids or [s for s in branch_sids if s != winner_sid]

                def _reclaim_pruned() -> int:
                    freed_total = 0
                    for psid in to_prune:
                        freed_total += self.engine.release_sequence(psid, keep_prefix_cache=False)
                    return freed_total

                reclaimed_by_pruning = await self._run_control_op(_reclaim_pruned)
                pruned_branches = [s.split(":")[-1] for s in to_prune]

            # 4. Final synthesis continuing from the winning branch's warm paged KV cache!
            synth_obs = (
                obs_map[winner_sid]
                if mode in ("best_of_n", "bon_pruned")
                else "\n".join(obs_map.values())
            )
            synth_ids = self.tokenizer.encode(f"\n[Observations]\n{synth_obs}\nassistant: ") or [1]
            t_syn = self._now_ms()
            final_gen = await self._submit_generation(
                seq_id=winner_sid,
                prompt_ids=synth_ids,
                max_new_tokens=48,
                temperature=0.0,
                continue_existing=True,
                keep_sequence_alive=False,
            )
            steps.append(
                LiveStepRecord(
                    turn_index=1,
                    branch_id=winner_sid.split(":")[-1],
                    worker_id="gpu-0",
                    routing={"selected_worker_id": "gpu-0", "strategy": "hf_paged_runtime"},
                    tool_call_json=None,
                    jump_forward_steps_saved=0,
                    total_decode_tokens=final_gen.total_tokens,
                    tool_result=None,
                    lease_decision={"action": "final_synthesis"},
                    hbm_hit_blocks=shared_prefix_blocks,
                    host_hit_blocks=0,
                    recompute_blocks=0,
                    turn_latency_ms=self._now_ms() - t_syn,
                )
            )
            final_answer = final_gen.output_text.strip() or f"Synthesized ({mode}): {synth_obs}"
        finally:
            def _cleanup_all() -> None:
                self.engine.release_sequence(root_seq)
                for b_sid in branch_sids:
                    self.engine.release_sequence(b_sid)

            await self._run_control_op(_cleanup_all)

        wall_ms = self._now_ms() - t0
        self.metrics.observe("agent_jct_ms", wall_ms)
        self.metrics.inc("agent_jobs_completed", 1.0)
        return LiveAgentRunResult(
            job_id=job_id,
            trace_id=trace_id,
            mode=mode,
            prompt=prompt,
            final_answer=final_answer,
            total_wall_ms=wall_ms,
            steps=steps,
            pruned_branches=pruned_branches,
            kv_blocks_reclaimed_by_pruning=reclaimed_by_pruning,
            total_jump_forward_steps_saved=total_jf,
        )

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "execution_mode": "hf_paged_runtime",
            "model_id": self.model_id,
            "device": str(self.engine.device),
            "dtype": str(self.engine.dtype),
            "used_triton": self.engine.use_triton,
            "cuda_graphs_enabled": self.engine.cuda_graphs_enabled,
            "captured_graph_batch_sizes": self.engine.captured_graph_batch_sizes,
            "cuda_graph_replays": self.engine.cuda_graph_replays,
            "hbm_active_blocks": self.engine.active_hbm_blocks,
            "hbm_evictable_prefix_blocks": self.engine.evictable_prefix_blocks,
            "hbm_used_blocks": self.engine.used_hbm_blocks,
            "hbm_capacity": self.engine.offloader.num_hbm_blocks,
            "host_used_blocks": self.engine.used_host_blocks,
            "host_capacity": self.engine.offloader.num_host_blocks,
            "prefix_cache_hits_blocks": self.engine.prefix_cache_hits_blocks,
            "total_decode_batches": self.total_decode_batches,
            "max_decode_batch_size": self.max_decode_batch_size,
            "total_batched_decode_tokens": self.total_batched_decode_tokens,
            "lease_decisions": dict(self.lease_decisions_count),
            "early_offload_cancels": self.early_offload_cancels,
            "total_bytes_d2h": self.engine.offloader.total_bytes_d2h,
            "total_bytes_h2d": self.engine.offloader.total_bytes_h2d,
            "metrics": self.metrics.snapshot(),
            "recent_jobs": self.tracer.recent_jobs(limit=25),
        }


class LiveHFClusterRuntime:
    """Multi-replica real-weight HF PagedAttention cluster coordinated by ``PrefixAffinityRouter``.

    Syncs each replica's physical HBM Radix prefix blocks incrementally via
    ``KestrelPagedQwenEngine.drain_prefix_deltas()`` in O(|delta|) and routes incoming requests to
    maximize real physical HBM prefix hits while spilling under worker overload.
    """

    def __init__(
        self,
        workers: dict[str, LiveHFPagedRuntime],
        *,
        router_config: RouterConfig | None = None,
    ) -> None:
        if not workers:
            raise ValueError("LiveHFClusterRuntime requires at least one worker replica")
        self.workers = dict(workers)
        self.router = PrefixAffinityRouter(
            router_config or RouterConfig(strategy=RoutingStrategy.KESTREL_PREFIX_AFFINITY)
        )
        for wid, rt in self.workers.items():
            # Seed initial directory from existing physical HBM prefix blocks
            initial_hashes = {h: "hbm" for h in rt.engine.hbm_prefix_hashes()}
            rt.engine.drain_prefix_deltas()
            self.router.register_worker(
                WorkerDirectoryEntry(
                    worker_id=wid,
                    hardware=rt.hardware_profile,
                    block_size=rt.engine.block_size,
                    prefix_hashes=initial_hashes,
                )
            )

    def sync_worker_deltas(self) -> None:
        """Apply O(|delta|) physical Radix prefix additions/evictions and live load stats."""
        for wid, rt in self.workers.items():
            added, removed = rt.engine.drain_prefix_deltas()
            deltas: dict[int, str | None] = {h: "hbm" for h in added}
            for h in removed:
                deltas[h] = None
            queued = len(rt._pending_prefills)
            active = len(rt._active_decodes)
            cap = max(rt.engine.offloader.num_hbm_blocks, 1)
            est_q_ms = queued * 45.0 + active * 12.0
            self.router.apply_worker_delta(
                wid,
                prefix_deltas=deltas,
                estimated_queue_wait_ms=est_q_ms,
                active_seqs=active,
                hbm_utilization=rt.engine.used_hbm_blocks / cap,
                hbm_pressure=rt.engine.active_hbm_blocks / cap,
            )

    async def chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
        enable_jump_forward: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Route via PrefixAffinityRouter to the best live replica and run real paged inference."""
        self.sync_worker_deltas()
        first_rt = next(iter(self.workers.values()))
        prompt_text = first_rt.format_messages(messages)
        prompt_ids = first_rt.tokenizer.encode(prompt_text) or [1]
        decision = self.router.route(prompt_ids, session_key=session_id)
        chosen = self.workers[decision.selected_worker_id]

        resp = await chosen.chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            json_schema=json_schema,
            enable_jump_forward=enable_jump_forward,
            session_id=session_id,
        )
        self.sync_worker_deltas()
        resp["kestrel"]["worker_id"] = decision.selected_worker_id
        resp["kestrel"]["routing"] = decision.to_dict()
        return resp

    def status_snapshot(self) -> dict[str, Any]:
        self.sync_worker_deltas()
        return {
            "execution_mode": "hf_paged_cluster",
            "router": {
                "strategy": self.router.config.strategy.value,
                "total_routed": self.router.total_routed,
                "total_affinity_hits": self.router.total_affinity_hits,
                "total_affinity_breaks": self.router.total_affinity_breaks,
            },
            "workers": {wid: rt.status_snapshot() for wid, rt in self.workers.items()},
        }
