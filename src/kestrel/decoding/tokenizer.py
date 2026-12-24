"""Unified tokenizer protocol with a fast local subword tokenizer and HuggingFace adapter."""

from __future__ import annotations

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
                # Non-ASCII fallback: encode UTF-8 bytes as hex escape or drop safely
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
    """Adapter wrapping any HuggingFace ``PreTrainedTokenizerBase`` (e.g., Qwen2.5/Llama3)."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer
        self._vocab_size = int(len(hf_tokenizer))
        self._eos_id = int(
            hf_tokenizer.eos_token_id if hf_tokenizer.eos_token_id is not None else 0
        )
        # Pre-decode each single token ID once for O(1) FSM vocabulary indexing
        self._pieces: list[str] = []
        special_ids = set(getattr(hf_tokenizer, "all_special_ids", []) or [])
        for tid in range(self._vocab_size):
            if tid in special_ids:
                self._pieces.append("")
            else:
                try:
                    self._pieces.append(
                        hf_tokenizer.decode([tid], skip_special_tokens=False)
                    )
                except Exception:
                    self._pieces.append("")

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
