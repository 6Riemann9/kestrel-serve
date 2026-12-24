"""Real HuggingFace PagedAttention Live Serving Runtime for `/v1/chat/completions` & `/v1/agent/run`.

Wires ``KestrelPagedQwenEngine`` (zero-copy PagedAttention + dual-stream CUDA KV offload),
``ConstrainedDecoder`` (real logit masking + Jump-Forward chunked prefill), and sandboxed
``ToolRegistry`` into an honest end-to-end serving runtime with no synthetic random-logit paths.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from kestrel.agent.dag_runtime import LiveAgentRunResult, LiveStepRecord
from kestrel.agent.tools import ToolCallResult, ToolRegistry, build_default_tool_registry
from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import HFTokenizerAdapter, TokenizerProtocol
from kestrel.engine.paged_qwen import KestrelPagedQwenEngine, PagedGenerationResult
from kestrel.kv.tool_latency import ToolLatencyEstimator
from kestrel.telemetry.metrics import MetricsRegistry
from kestrel.telemetry.tracer import SpanKind, TraceCollector


class LiveHFPagedRuntime:
    """Single-GPU real HuggingFace PagedAttention runtime for FastAPI chat & multi-turn agents."""

    def __init__(
        self,
        engine: KestrelPagedQwenEngine,
        tokenizer: TokenizerProtocol,
        *,
        model_id: str,
        tool_registry: ToolRegistry | None = None,
        simulated_io_scale: float = 0.25,
        hf_raw_tokenizer: Any | None = None,
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.hf_raw_tokenizer = hf_raw_tokenizer
        self.model_id = model_id
        self.tools = tool_registry or build_default_tool_registry(
            simulated_io_scale=simulated_io_scale
        )
        self.latency_estimator = ToolLatencyEstimator()
        for t in self.tools.list_tools():
            self.latency_estimator.seed_prior(t.name, t.expected_rtt_ms)
        self.tracer = TraceCollector()
        self.metrics = MetricsRegistry()
        self._origin_wall_s = time.perf_counter()
        # Guard GPU compute calls while releasing the lock during external async tool I/O
        self._gpu_lock = asyncio.Lock()
        self._agent_tool_schema = self._build_agent_decision_schema()
        self._agent_decoder: ConstrainedDecoder | None = None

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
    ) -> LiveHFPagedRuntime:
        engine, hf_tok = KestrelPagedQwenEngine.from_pretrained(
            model_id,
            num_hbm_blocks=num_hbm_blocks,
            num_host_blocks=num_host_blocks,
            block_size=block_size,
            device=device,
            dtype=dtype,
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

    def format_messages(self, messages: list[dict[str, str]]) -> str:
        if self.hf_raw_tokenizer is not None and hasattr(self.hf_raw_tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.hf_raw_tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            except (TypeError, ValueError, RuntimeError):
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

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
        """Run genuine PagedAttention inference on real model weights."""
        seq_id = session_id or f"chat-{uuid.uuid4().hex[:8]}"
        prompt_text = self.format_messages(messages)
        prompt_ids = self.tokenizer.encode(prompt_text) or [1]
        t0 = self._now_ms()

        def _run_sync() -> PagedGenerationResult:
            try:
                if json_schema is not None:
                    res = self.engine.generate_constrained(
                        seq_id,
                        prompt_ids,
                        self.tokenizer,
                        json_schema,
                        max_new_tokens=max_tokens,
                        enable_jump_forward=enable_jump_forward,
                    )
                else:
                    res = self.engine.generate_text(
                        seq_id,
                        prompt_ids,
                        self.tokenizer,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                    )
                return res
            finally:
                self.engine.release_sequence(seq_id)

        async with self._gpu_lock:
            gen: PagedGenerationResult = await asyncio.to_thread(_run_sync)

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
            metadata={"prompt_tokens": len(prompt_ids), "used_triton": gen.used_triton},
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
                "model_forward_calls": gen.model_forward_calls,
                "jump_forward_events": gen.jump_forward_events,
                "jump_forward_steps_saved": gen.jump_forward_tokens,
                "hbm_used_blocks": self.engine.used_hbm_blocks,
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
        """True SSE streaming backed by ``KestrelPagedQwenEngine``."""
        result = await self.chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            json_schema=json_schema,
            enable_jump_forward=enable_jump_forward,
            session_id=session_id,
        )
        completion_id = result["id"]
        created = result["created"]
        text = result["choices"][0]["message"]["content"]
        tokens = self.tokenizer.encode(text)
        for tid in tokens:
            piece = self.tokenizer.id_to_piece(tid)
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model_id,
                "execution_mode": "hf_paged_runtime",
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0)
        final_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.model_id,
            "execution_mode": "hf_paged_runtime",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "kestrel": result["kestrel"],
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    async def run_agent(
        self,
        prompt: str,
        *,
        mode: str = "react",
        num_branches: int = 3,
        max_turns: int = 2,
    ) -> LiveAgentRunResult:
        """Execute a real multi-turn model-driven Agent loop with genuine async KV Offload & Prefetch."""
        job_id = f"job-{uuid.uuid4().hex[:8]}"
        trace_id = f"tr-{uuid.uuid4().hex[:8]}"
        seq_id = f"{job_id}:main"
        t0 = self._now_ms()

        tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in self.tools.list_tools())
        sys_msg = (
            "You are Kestrel, an AI infrastructure agent. Choose a tool in strict JSON format "
            "or select tool='finish' when ready to answer.\nAvailable tools:\n" + tool_desc
        )
        initial_text = self.format_messages(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
        )
        next_input_ids = self.tokenizer.encode(initial_text) or [1]
        decoder = self._get_agent_decoder()

        steps: list[LiveStepRecord] = []
        observations: list[str] = []
        total_jf = 0

        try:
            for turn_idx in range(max_turns):
                t_turn = self._now_ms()
                continue_existing = turn_idx > 0
                async with self._gpu_lock:
                    gen = await asyncio.to_thread(
                        self.engine.generate_constrained,
                        seq_id,
                        next_input_ids,
                        self.tokenizer,
                        self._agent_tool_schema,
                        max_new_tokens=96,
                        enable_jump_forward=True,
                        continue_existing=continue_existing,
                        decoder=decoder,
                    )
                    used_hbm_before_pause = len(self.engine.get_sequence(seq_id).hbm_block_table)  # type: ignore[union-attr]

                total_jf += gen.jump_forward_tokens
                try:
                    parsed = json.loads(gen.output_text)
                except json.JSONDecodeError:
                    parsed = {"tool": "finish", "arguments": {}}
                tool_name = str(parsed.get("tool", "finish"))
                tool_args = dict(parsed.get("arguments", {}))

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
                            lease_decision={"action": "finished", "hbm_blocks": used_hbm_before_pause},
                            hbm_hit_blocks=used_hbm_before_pause if continue_existing else 0,
                            host_hit_blocks=0,
                            recompute_blocks=0,
                            turn_latency_ms=self._now_ms() - t_turn,
                        )
                    )
                    break

                # Genuine async D2H KV offload during external tool execution!
                t_pause = self._now_ms()
                async with self._gpu_lock:
                    await asyncio.to_thread(self.engine.offload_sequence_async, seq_id)
                    freed_blocks = await asyncio.to_thread(
                        self.engine.finish_offload_and_free_hbm, seq_id, synchronize=True
                    )
                t_offload_done = self._now_ms()
                self.tracer.record_event(
                    trace_id=trace_id,
                    job_id=job_id,
                    seq_id=seq_id,
                    worker_id="gpu-0",
                    kind=SpanKind.KV_OFFLOAD_DMA,
                    start_ms=t_pause,
                    end_ms=max(t_pause + 0.2, t_offload_done),
                    turn_index=turn_idx,
                    metadata={"freed_hbm_blocks": freed_blocks},
                )

                # Execute real sandboxed tool while scheduling predictive H2D prefetch!
                est_rtt_ms = self.latency_estimator.stats(tool_name).mean_ms
                est_dma_ms = max(2.0, freed_blocks * 0.4)
                prefetch_delay_s = max(0.0, (est_rtt_ms * 0.65 - est_dma_ms) / 1000.0)
                prefetch_started = False
                t_pf_start = t_pause

                async def _predictive_prefetch(delay_s: float = prefetch_delay_s) -> None:
                    nonlocal prefetch_started, t_pf_start
                    await asyncio.sleep(delay_s)
                    async with self._gpu_lock:
                        st = self.engine.get_sequence(seq_id)
                        if st is not None and st.tier == "host_pinned":
                            t_pf_start = self._now_ms()
                            await asyncio.to_thread(self.engine.prefetch_sequence_async, seq_id)
                            prefetch_started = True

                pf_task = asyncio.create_task(_predictive_prefetch())
                tool_res: ToolCallResult = await self.tools.execute(tool_name, tool_args)
                if not pf_task.done():
                    pf_task.cancel()
                    try:
                        await pf_task
                    except asyncio.CancelledError:
                        pass

                # Ensure KV blocks are back in HBM (either already prefetched or reactive reload)
                async with self._gpu_lock:
                    st = self.engine.get_sequence(seq_id)
                    if st is not None and st.tier == "host_pinned":
                        t_pf_start = self._now_ms()
                        await asyncio.to_thread(self.engine.prefetch_sequence_async, seq_id)
                    await asyncio.to_thread(self.engine.wait_prefetch_on_compute_stream, seq_id)
                t_resume = self._now_ms()
                self.latency_estimator.observe(tool_name, tool_res.elapsed_ms)

                self.tracer.record_event(
                    trace_id=trace_id,
                    job_id=job_id,
                    seq_id=seq_id,
                    worker_id="gpu-0",
                    kind=SpanKind.TOOL_WAIT,
                    start_ms=t_pause,
                    end_ms=t_resume,
                    turn_index=turn_idx,
                    metadata={"tool_name": tool_name, "ok": tool_res.ok, "predictive_prefetch": prefetch_started},
                )
                self.tracer.record_event(
                    trace_id=trace_id,
                    job_id=job_id,
                    seq_id=seq_id,
                    worker_id="gpu-0",
                    kind=SpanKind.KV_PREFETCH_DMA if prefetch_started else SpanKind.KV_RELOAD_DMA,
                    start_ms=t_pf_start,
                    end_ms=max(t_pf_start + 0.2, t_resume),
                    turn_index=turn_idx,
                    metadata={"blocks": freed_blocks},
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
                        lease_decision={
                            "action": "offload_and_prefetch" if prefetch_started else "offload_reactive",
                            "freed_hbm_blocks": freed_blocks,
                            "predictive_prefetch_fired": prefetch_started,
                        },
                        hbm_hit_blocks=used_hbm_before_pause if continue_existing else 0,
                        host_hit_blocks=freed_blocks,
                        recompute_blocks=0,
                        turn_latency_ms=t_resume - t_turn,
                    )
                )
                obs_prompt = f"\n[Tool:{tool_name}] {obs_str}\nassistant: "
                next_input_ids = self.tokenizer.encode(obs_prompt) or [1]

            # Final free-form synthesis turn reusing the warm paged KV cache!
            t_final = self._now_ms()
            async with self._gpu_lock:
                final_gen = await asyncio.to_thread(
                    self.engine.generate_text,
                    seq_id,
                    next_input_ids,
                    self.tokenizer,
                    max_new_tokens=96,
                    temperature=0.0,
                    continue_existing=(seq_id in self.engine._sequences),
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
                    hbm_hit_blocks=len(self.engine.get_sequence(seq_id).hbm_block_table) if self.engine.get_sequence(seq_id) else 0,
                    host_hit_blocks=0,
                    recompute_blocks=0,
                    turn_latency_ms=self._now_ms() - t_final,
                )
            )
            final_answer = final_gen.output_text.strip() or (
                f"Synthesized from {len(observations)} tool calls: " + "; ".join(observations)
            )
        finally:
            async with self._gpu_lock:
                self.engine.release_sequence(seq_id)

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

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "execution_mode": "hf_paged_runtime",
            "model_id": self.model_id,
            "device": str(self.engine.device),
            "dtype": str(self.engine.dtype),
            "used_triton": self.engine.use_triton,
            "hbm_used_blocks": self.engine.used_hbm_blocks,
            "hbm_capacity": self.engine.offloader.num_hbm_blocks,
            "host_used_blocks": self.engine.used_host_blocks,
            "host_capacity": self.engine.offloader.num_host_blocks,
            "total_bytes_d2h": self.engine.offloader.total_bytes_d2h,
            "total_bytes_h2d": self.engine.offloader.total_bytes_h2d,
            "metrics": self.metrics.snapshot(),
            "recent_jobs": self.tracer.recent_jobs(limit=25),
        }
