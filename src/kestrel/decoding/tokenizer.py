"""Unified tokenizer protocol with a fast local subword tokenizer and cached HuggingFace adapter.

``HFTokenizerAdapter`` avoids the classic O(|V|) per-token Python FFI loop (calling
``hf_tokenizer.decode([tid])`` 150,000+ times on Qwen2.5/Llama3) by reading ``get_vocab()``
once, decoding Byte-Level BPE / SentencePiece tokens in bulk in pure Python, and persisting
the decoded piece table to disk (``~/.cache/kestrel/tokenizer_index``) for millisecond warm loads.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Protocol


class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface required by Kestrel KV pool & FSM decoder."""

    @property
    def vocab_size(self) -> int: ...

    @property
    def eos_token_id(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...

    def id_to_piece(self, token_id: int) -> str: ...


def _build_gpt2_unicode_to_byte() -> dict[str, int]:
    """Invert the standard GPT-2 / Qwen2 / Llama-3 Byte-Level BPE unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_UNICODE_TO_BYTE: dict[str, int] = _build_gpt2_unicode_to_byte()
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "kestrel" / "tokenizer_index"


class SimpleSubwordTokenizer:
    """Deterministic greedy longest-match subword tokenizer for CPU testing & serving.

    Includes all printable ASCII characters (guaranteeing lossless roundtrip for any
    ASCII/JSON string) plus common JSON, English, Python, SQL, and Agent tool subwords.
    """

    def __init__(self, extra_tokens: list[str] | None = None) -> None:
        self._eos_id = 0
        vocab: list[str] = ["<eos>"]

        # Printable ASCII + whitespace (lossless base alphabet)
        for code in range(32, 127):
            vocab.append(chr(code))
        vocab.extend(["\n", "\t"])

        # Common JSON / Agent / Tool-call / Code subwords
        common_pieces = [
            '{"', '"}', '": "', '": ', '", "', '", ', ']}', '}]', '":', '",',
            'true', 'false', 'null',
            'tool', 'arguments', 'action', 'thought', 'result', 'status', 'error',
            'query', 'code', 'path', 'limit', 'timeout', 'expression', 'sql',
            'python_exec', 'sql_query', 'doc_search', 'shell_test', 'web_fetch',
            'calc', 'search', 'SELECT', 'FROM', 'WHERE', 'ORDER BY', 'LIMIT',
            'def ', 'return ', 'import ', 'print(', 'for ', 'in ', 'range(',
            'the ', 'and ', 'for ', 'with ', 'that ', 'this ', 'from ',
            'latency', 'cache', 'prefix', 'kv', 'agent', 'worker', 'block',
            'score', 'branch', 'step', 'answer', 'summary', 'analysis',
            '00', '10', '20', '50', '100', '200', '500', '1000',
            '  ', '    ', '\\n', '\\"',
        ]
        if extra_tokens:
            common_pieces.extend(extra_tokens)

        seen = set(vocab)
        for p in common_pieces:
            if p and p not in seen:
                vocab.append(p)
                seen.add(p)

        self._id_to_str: list[str] = vocab
        self._str_to_id: dict[str, int] = {s: i for i, s in enumerate(vocab)}
        self._max_piece_len = max(len(s) for s in vocab[1:])

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_str)

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    def id_to_piece(self, token_id: int) -> str:
        if 0 <= token_id < len(self._id_to_str):
            return self._id_to_str[token_id]
        return ""

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            max_l = min(self._max_piece_len, n - i)
            for length in range(max_l, 0, -1):
                piece = text[i : i + length]
                tid = self._str_to_id.get(piece)
                if tid is not None:
                    ids.append(tid)
                    i += length
                    matched = True
                    break
            if not matched:
                ch = text[i]
                for b in ch.encode("utf-8"):
                    hex_str = f"\\u{b:04x}"
                    for hc in hex_str:
                        ids.append(self._str_to_id.get(hc, self._str_to_id["?"]))
                i += 1
        return ids

    def decode(self, token_ids: list[int]) -> str:
        parts = []
        for tid in token_ids:
            if tid == self._eos_id:
                break
            if 0 <= tid < len(self._id_to_str):
                parts.append(self._id_to_str[tid])
        return "".join(parts)


class HFTokenizerAdapter:
    """Fast adapter wrapping any HuggingFace ``PreTrainedTokenizerBase`` (e.g., Qwen2.5/Llama3).

    Uses single-shot ``get_vocab()`` + fast Byte-Level BPE / SentencePiece decoding and
    optional on-disk caching (``cache_dir``) so 152K-vocab tokenizers load in milliseconds
    instead of calling ``decode([tid])`` 152K times.
    """

    def __init__(
        self,
        hf_tokenizer: Any,
        *,
        cache_dir: str | Path | None = _DEFAULT_CACHE_DIR,
    ) -> None:
        t0 = time.perf_counter()
        self._tok = hf_tokenizer
        self._vocab_size = len(hf_tokenizer)
        self._eos_id = int(
            hf_tokenizer.eos_token_id if hf_tokenizer.eos_token_id is not None else 0
        )
        self.loaded_from_cache = False

        vocab = hf_tokenizer.get_vocab() if hasattr(hf_tokenizer, "get_vocab") else {}
        cache_path = self._resolve_cache_path(hf_tokenizer, vocab, cache_dir)

        pieces: list[str] | None = None
        if cache_path is not None and cache_path.exists():
            try:
                cached_obj = json.loads(cache_path.read_text(encoding="utf-8"))
                if (
                    isinstance(cached_obj, dict)
                    and cached_obj.get("vocab_size") == self._vocab_size
                    and isinstance(cached_obj.get("pieces"), list)
                    and len(cached_obj["pieces"]) == self._vocab_size
                ):
                    pieces = cached_obj["pieces"]
                    self.loaded_from_cache = True
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pieces = None

        if pieces is None:
            pieces = self._build_piece_table_fast(hf_tokenizer, vocab)
            if cache_path is not None:
                self._save_cache_atomic(cache_path, pieces)

        self._pieces: list[str] = pieces
        self.build_ms: float = round((time.perf_counter() - t0) * 1000.0, 2)

    def _resolve_cache_path(
        self,
        hf_tokenizer: Any,
        vocab: dict[str, int],
        cache_dir: str | Path | None,
    ) -> Path | None:
        if cache_dir is None:
            return None
        name = str(getattr(hf_tokenizer, "name_or_path", type(hf_tokenizer).__name__))
        h = hashlib.sha256()
        h.update(f"{name}|{self._vocab_size}|{self._eos_id}|".encode())
        # Fingerprint deterministic vocab samples to invalidate automatically on vocab edits
        if vocab:
            items = sorted(vocab.items(), key=lambda kv: kv[1])
            sample = items[:32] + items[-32:]
            h.update(repr(sample).encode("utf-8", errors="ignore"))
        return Path(cache_dir) / f"tok_{h.hexdigest()[:16]}.json"

    def _save_cache_atomic(self, cache_path: Path, pieces: list[str]) -> None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(f".tmp.{os.getpid()}")
            payload = {"vocab_size": self._vocab_size, "pieces": pieces}
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, cache_path)
        except OSError:
            pass

    def _build_piece_table_fast(
        self, hf_tokenizer: Any, vocab: dict[str, int]
    ) -> list[str]:
        pieces = [""] * self._vocab_size
        special_ids = set(getattr(hf_tokenizer, "all_special_ids", []) or [])

        if vocab:
            # Detect Byte-Level BPE (Qwen2/Qwen2.5/GPT-2/Llama-3) vs SentencePiece vs generic
            is_byte_bpe = ("Ġ" in vocab) or ("Ċ" in vocab) or any(
                k.startswith("Ġ") for k in list(vocab.keys())[:2000]
            )
            is_sentencepiece = (not is_byte_bpe) and any(
                k.startswith("▁") for k in list(vocab.keys())[:2000]
            )

            if is_byte_bpe:
                u2b = _GPT2_UNICODE_TO_BYTE
                for raw_tok, tid in vocab.items():
                    if tid < 0 or tid >= self._vocab_size or tid in special_ids:
                        continue
                    try:
                        raw_bytes = bytes(u2b[ch] for ch in raw_tok)
                        decoded = raw_bytes.decode("utf-8", errors="strict")
                        pieces[tid] = decoded
                    except (KeyError, UnicodeDecodeError):
                        # Partial multi-byte UTF-8 fragment or special token: skip for clean FSM
                        pieces[tid] = ""
                return pieces

            if is_sentencepiece:
                for raw_tok, tid in vocab.items():
                    if tid < 0 or tid >= self._vocab_size or tid in special_ids:
                        continue
                    if raw_tok.startswith("<0x") and raw_tok.endswith(">") and len(raw_tok) == 6:
                        try:
                            b = int(raw_tok[3:5], 16)
                            pieces[tid] = bytes([b]).decode("utf-8", errors="strict")
                        except (ValueError, UnicodeDecodeError):
                            pieces[tid] = ""
                    else:
                        pieces[tid] = raw_tok.replace("▁", " ")
                return pieces

        # Fallback: batched decode in chunks of 4096 (vastly faster than per-token Python loop)
        active_ids = [tid for tid in range(self._vocab_size) if tid not in special_ids]
        if hasattr(hf_tokenizer, "batch_decode"):
            chunk_size = 4096
            for i in range(0, len(active_ids), chunk_size):
                batch = active_ids[i : i + chunk_size]
                decoded_batch = hf_tokenizer.batch_decode(
                    [[tid] for tid in batch], skip_special_tokens=False
                )
                for tid, text in zip(batch, decoded_batch):
                    pieces[tid] = "" if "\ufffd" in text else text
            return pieces

        for tid in active_ids:
            try:
                text = hf_tokenizer.decode([tid], skip_special_tokens=False)
                pieces[tid] = "" if "\ufffd" in text else text
            except (TypeError, ValueError, RuntimeError):
                pieces[tid] = ""
        return pieces

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    def id_to_piece(self, token_id: int) -> str:
        if 0 <= token_id < self._vocab_size:
            return self._pieces[token_id]
        return ""

    def encode(self, text: str) -> list[int]:
        return [int(x) for x in self._tok.encode(text, add_special_tokens=False)]

    def decode(self, token_ids: list[int]) -> str:
        return str(self._tok.decode(token_ids, skip_special_tokens=True))
