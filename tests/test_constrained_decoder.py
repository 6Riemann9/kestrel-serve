"""Rigorous conformance, fuzzing, and Jump-Forward tests for ConstrainedDecoder & CharDFA."""

from __future__ import annotations

import json

import jsonschema
import numpy as np

from kestrel.decoding.constrained_decoder import ConstrainedDecoder
from kestrel.decoding.tokenizer import SimpleSubwordTokenizer

COMPLEX_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": ["python_exec", "sql_query", "doc_search"]},
        "arguments": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 16},
                "limit": {"type": "integer"},
                "threshold": {"type": "number"},
                "strict": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string", "maxLength": 8}, "maxItems": 3},
            },
            "required": ["query", "limit", "threshold", "strict", "tags"],
        },
    },
    "required": ["tool", "arguments"],
}


def test_random_logit_fuzzing_100pct_json_schema_conformance() -> None:
    """Even under completely random/adversarial logits, 100% of outputs MUST pass jsonschema.validate."""
    tok = SimpleSubwordTokenizer()
    decoder = ConstrainedDecoder(COMPLEX_TOOL_SCHEMA, tok)

    for seed in range(25):
        rng = np.random.default_rng(seed)

        def _noisy_logits(_gen: list[int], _rng: np.random.Generator = rng) -> np.ndarray:
            arr = _rng.normal(0.0, 2.0, size=tok.vocab_size)
            # Bias closing quotes/digits slightly so random strings terminate cleanly within max_tokens
            for piece in ('"', "0", "5", "]", "}", "true", "false"):
                for tid in tok.encode(piece):
                    arr[tid] += 1.2
            return arr

        stats = decoder.generate(_noisy_logits, max_tokens=160, enable_jump_forward=True)
        parsed = json.loads(stats.output_text)
        jsonschema.validate(instance=parsed, schema=COMPLEX_TOOL_SCHEMA)
        assert parsed["tool"] in ("python_exec", "sql_query", "doc_search")
        assert isinstance(parsed["arguments"]["limit"], int)
        assert isinstance(parsed["arguments"]["strict"], bool)
        assert isinstance(parsed["arguments"]["tags"], list)
        assert stats.jump_forward_events >= 3
        assert stats.step_reduction_ratio > 0.25


def test_jump_forward_produces_identical_valid_json_with_fewer_forward_steps() -> None:
    tok = SimpleSubwordTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["python_exec", "sql_query"]},
            "arguments": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["code", "timeout"],
            },
        },
        "required": ["tool", "arguments"],
    }
    decoder = ConstrainedDecoder(schema, tok)
    target = '{"tool": "python_exec", "arguments": {"code": "2+2", "timeout": 500}}'

    def _guided(gen: list[int]) -> np.ndarray:
        prefix = tok.decode(gen)
        logits = np.full(tok.vocab_size, -5.0, dtype=np.float64)
        rem = target[len(prefix) :]
        if not rem:
            logits[tok.eos_token_id] = 10.0
            return logits
        for tid in range(1, tok.vocab_size):
            piece = tok.id_to_piece(tid)
            if piece and rem.startswith(piece):
                logits[tid] = float(len(piece))
        return logits

    std = decoder.generate(_guided, max_tokens=128, enable_jump_forward=False)
    jf = decoder.generate(_guided, max_tokens=128, enable_jump_forward=True)

    assert json.loads(std.output_text) == json.loads(target)
    assert json.loads(jf.output_text) == json.loads(target)
    # Jump-Forward MUST cut model forward calls by >40% on structured JSON tool calls!
    assert jf.model_forward_steps < std.model_forward_steps * 0.60
    assert jf.jump_forward_tokens > 0
    # Mask cache must actively hit on repeated states
    assert decoder.cache_hits > 0


def test_hf_tokenizer_adapter_fast_150k_vocab_build_and_disk_cache(tmp_path) -> None:
    """Verify HFTokenizerAdapter avoids 150K decode() calls and loads warm cache in milliseconds."""
    from kestrel.decoding.tokenizer import HFTokenizerAdapter

    class _FakeQwenByteBPETokenizer:
        name_or_path = "fake-qwen2.5-152k"
        eos_token_id = 0

        def __init__(self) -> None:
            self.all_special_ids = [0, 1]
            self.decode_calls = 0
            self._vocab = {
                "<|endoftext|>": 0,
                "<|im_end|>": 1,
                '{"': 2,
                "Ġtool": 3,
                "Ċ": 4,
                "sql_query": 5,
            }
            for tid in range(6, 151936):
                self._vocab[f"Ġtok{tid}"] = tid

        def __len__(self) -> int:
            return 151936

        def get_vocab(self) -> dict[str, int]:
            return self._vocab

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            self.decode_calls += 1
            raise AssertionError("Fast Byte-Level BPE path must NOT loop over decode([tid])!")

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [2]

    fake = _FakeQwenByteBPETokenizer()
    cold = HFTokenizerAdapter(fake, cache_dir=tmp_path)
    assert fake.decode_calls == 0
    assert cold.loaded_from_cache is False
    assert cold.build_ms < 2500.0
    assert cold.id_to_piece(0) == ""
    assert cold.id_to_piece(2) == '{"'
    assert cold.id_to_piece(3) == " tool"
    assert cold.id_to_piece(4) == "\n"
    assert cold.id_to_piece(100) == " tok100"

    warm = HFTokenizerAdapter(fake, cache_dir=tmp_path)
    assert warm.loaded_from_cache is True
    assert warm.build_ms < 500.0
    assert warm.id_to_piece(3) == " tool"

