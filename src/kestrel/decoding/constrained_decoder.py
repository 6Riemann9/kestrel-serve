"""Token-Level Constrained Logit Masker with State Mask Cache & Jump-Forward Engine.

Architecture notes:
- Default backend (``backend="kestrel_fsm"``): zero-dependency lightweight Character DFA
  designed to demonstrate singular-chain Jump-Forward compression and O(1) first-char mask
  caching across arbitrary tokenizers.
- Optional production backend (``backend="xgrammar"``): when ``xgrammar`` is installed,
  exposes ``xgrammar.GrammarCompiler`` integration for full RFC-8259 JSON Schema grammars.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kestrel.decoding.json_schema_fsm import CharDFA, compile_json_schema_to_dfa
from kestrel.decoding.tokenizer import TokenizerProtocol


@dataclass
class JumpForwardResult:
    """Result of checking or executing a singular-chain Jump-Forward advance."""

    jumped: bool
    forced_text: str
    forced_token_ids: list[int]
    new_state: int


@dataclass
class DecodeStats:
    """Telemetry for a single constrained structured generation run."""

    output_text: str
    token_ids: list[int]
    total_tokens: int
    model_forward_steps: int
    jump_forward_events: int
    jump_forward_tokens: int
    mask_cache_hits: int
    mask_cache_misses: int
    forced_spans: list[str] = field(default_factory=list)

    @property
    def step_reduction_ratio(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.model_forward_steps / self.total_tokens))


def xgrammar_available() -> bool:
    """Return True if optional ``xgrammar`` constrained-decoding backend is installed."""
    return importlib.util.find_spec("xgrammar") is not None


class ConstrainedDecoder:
    """FSM-guided logit masker and Jump-Forward decoder for any ``TokenizerProtocol``."""

    def __init__(
        self,
        schema: dict[str, Any],
        tokenizer: TokenizerProtocol,
        *,
        min_jump_chars: int = 2,
        backend: str = "kestrel_fsm",
    ) -> None:
        if backend not in ("kestrel_fsm", "xgrammar"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'kestrel_fsm' or 'xgrammar'")
        self.schema = schema
        self.tokenizer = tokenizer
        self.min_jump_chars = min_jump_chars
        self.backend = backend
        self._xgrammar_matcher: Any | None = None
        if backend == "xgrammar":
            if not xgrammar_available():
                raise ImportError(
                    "backend='xgrammar' requires the optional 'xgrammar' package (`pip install xgrammar`)."
                )
            import xgrammar as xgr  # type: ignore[import-not-found]

            vocab_pieces = [tokenizer.id_to_piece(tid) for tid in range(tokenizer.vocab_size)]
            tok_info = xgr.TokenizerInfo(vocab_pieces, vocab_size=tokenizer.vocab_size)
            compiler = xgr.GrammarCompiler(tok_info)
            compiled = compiler.compile_json_schema(json.dumps(schema))
            self._xgrammar_matcher = xgr.GrammarMatcher(compiled)

        self.dfa: CharDFA = compile_json_schema_to_dfa(schema)

        # Index vocabulary tokens by their first character for fast state mask computation
        self._tokens_by_first_char: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for tid in range(tokenizer.vocab_size):
            if tid == tokenizer.eos_token_id:
                continue
            piece = tokenizer.id_to_piece(tid)
            if piece:
                self._tokens_by_first_char[piece[0]].append((tid, piece))

        # Memoized cache: dfa_state -> sorted numpy array of allowed token IDs
        self._mask_cache: dict[int, np.ndarray] = {}
        # Memoized GPU/torch allowed-index cache: (dfa_state, device_str) -> LongTensor
        self._torch_allowed_cache: dict[tuple[int, str], Any] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def allowed_token_ids(self, state: int) -> np.ndarray:
        """Return all vocabulary token IDs valid from ``state`` (cached O(1) after first visit)."""
        cached = self._mask_cache.get(state)
        if cached is not None:
            self.cache_hits += 1
            return cached

        self.cache_misses += 1
        allowed: list[int] = []
        if self.dfa.is_accepting(state):
            allowed.append(self.tokenizer.eos_token_id)

        edges = self.dfa.transitions.get(state, {})
        for first_ch in edges:
            for tid, piece in self._tokens_by_first_char.get(first_ch, ()):
                nxt = self.dfa.step_string(state, piece)
                if nxt is not None:
                    allowed.append(tid)

        arr = np.asarray(allowed, dtype=np.int64)
        self._mask_cache[state] = arr
        return arr

    def allowed_token_ids_torch(self, state: int, device: Any, vocab_limit: int) -> Any:
        """Return cached device-resident ``torch.LongTensor`` of valid token IDs (zero per-step D2H)."""
        import torch

        dev_key = (state, str(device), vocab_limit)
        cached = self._torch_allowed_cache.get(dev_key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        arr = self.allowed_token_ids(state)
        if arr.size > 0:
            arr = arr[arr < vocab_limit]
        t = torch.as_tensor(arr, dtype=torch.long, device=device)
        self._torch_allowed_cache[dev_key] = t
        return t

    def select_next_token_torch(self, logits_1d: Any, state: int) -> int | None:
        """Select highest-logit valid token directly on GPU/device (single 4-byte sync, zero vocab D2H)."""
        import torch

        valid_ids = self.allowed_token_ids_torch(state, logits_1d.device, int(logits_1d.shape[-1]))
        if int(valid_ids.numel()) == 0:
            return None
        cand_logits = logits_1d.index_select(0, valid_ids)
        best_pos = torch.argmax(cand_logits)
        selected = torch.where(
            torch.isfinite(cand_logits[best_pos]),
            valid_ids[best_pos],
            valid_ids.new_full((), -1),
        )
        tid = int(selected.item())
        return None if tid < 0 else tid

    def apply_logit_mask(self, logits: np.ndarray, state: int) -> np.ndarray:
        """Mask out all schema-invalid tokens by setting their logits to ``-inf``."""
        allowed = self.allowed_token_ids(state)
        masked = np.full_like(logits, -np.inf, dtype=np.float64)
        if allowed.size > 0:
            valid = allowed[allowed < logits.shape[-1]]
            masked[valid] = logits[valid]
        return masked

    def try_jump_forward(self, state: int) -> JumpForwardResult:
        """Attempt to fast-forward a deterministic singular character chain."""
        forced_text, next_state = self.dfa.get_singular_chain(state)
        if len(forced_text) < self.min_jump_chars:
            return JumpForwardResult(False, "", [], state)

        forced_ids = self.tokenizer.encode(forced_text)
        if not forced_ids:
            return JumpForwardResult(False, "", [], state)

        # Safety verification: re-decode token pieces and confirm exact roundtrip match
        reconstructed = "".join(self.tokenizer.id_to_piece(t) for t in forced_ids)
        if reconstructed != forced_text:
            return JumpForwardResult(False, "", [], state)

        verified_state = self.dfa.step_string(state, reconstructed)
        if verified_state != next_state:
            return JumpForwardResult(False, "", [], state)

        return JumpForwardResult(
            jumped=True,
            forced_text=forced_text,
            forced_token_ids=forced_ids,
            new_state=next_state,
        )

    def generate(
        self,
        logit_fn: Callable[[list[int]], np.ndarray],
        *,
        max_tokens: int = 128,
        enable_jump_forward: bool = True,
    ) -> DecodeStats:
        """Run complete constrained decoding loop against any logit provider.

        ``logit_fn(generated_token_ids)`` returns a 1-D numpy array of shape ``[vocab_size]``.
        This works identically with a real PyTorch/HuggingFace model forward pass on Colab
        AND with synthetic/unit-test logit functions on CPU.
        """
        state = self.dfa.start_state
        generated: list[int] = []
        forward_steps = 0
        jump_events = 0
        jump_tokens = 0
        forced_spans: list[str] = []
        hits_before = self.cache_hits
        misses_before = self.cache_misses

        while len(generated) < max_tokens:
            if enable_jump_forward:
                jf = self.try_jump_forward(state)
                if jf.jumped:
                    generated.extend(jf.forced_token_ids)
                    state = jf.new_state
                    jump_events += 1
                    jump_tokens += len(jf.forced_token_ids)
                    forced_spans.append(jf.forced_text)
                    if self.dfa.is_accepting(state) and not self.dfa.transitions.get(state):
                        break
                    continue

            if self.dfa.is_accepting(state) and not self.dfa.transitions.get(state):
                break

            logits = logit_fn(generated)
            forward_steps += 1
            masked = self.apply_logit_mask(logits, state)
            next_tid = int(np.argmax(masked))
            if not np.isfinite(masked[next_tid]):
                break

            if next_tid == self.tokenizer.eos_token_id:
                break

            piece = self.tokenizer.id_to_piece(next_tid)
            nxt_state = self.dfa.step_string(state, piece)
            if nxt_state is None:
                raise RuntimeError(
                    f"FSM invariant violation: allowed token {next_tid} ({piece!r}) failed transition from {state}"
                )
            generated.append(next_tid)
            state = nxt_state

        return DecodeStats(
            output_text=self.tokenizer.decode(generated),
            token_ids=generated,
            total_tokens=len(generated),
            model_forward_steps=forward_steps,
            jump_forward_events=jump_events,
            jump_forward_tokens=jump_tokens,
            mask_cache_hits=self.cache_hits - hits_before,
            mask_cache_misses=self.cache_misses - misses_before,
            forced_spans=forced_spans,
        )
