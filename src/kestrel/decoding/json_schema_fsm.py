"""JSON Schema to Compressed Character-Level Deterministic Finite Automaton (DFA) Compiler.

Compiles structured tool-call JSON Schemas into a compact character-level DFA supporting:
- Nested ``object`` with canonical property order (required + optional fields)
- ``string`` (with ``enum`` prefix-trie compression, ``maxLength``, and JSON escapes)
- ``integer`` (signed/unsigned canonical JSON integers)
- ``number`` (signed/unsigned JSON decimals)
- ``boolean`` (``true`` | ``false``)
- ``array`` of scalar items (bounded or unbounded)

Crucially, exposes ``get_singular_chain(state)`` which walks consecutive single-outgoing-edge
transitions to discover maximal deterministic literal substrings for **Jump-Forward Decoding**
(e.g., ``{"tool": "``, ``", "arguments": {"``, and unique enum suffix completions!).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# Safe printable JSON string characters (excluding raw quote and backslash which have explicit transitions)
_SAFE_STRING_CHARS: tuple[str, ...] = tuple(
    chr(c) for c in range(32, 127) if chr(c) not in ('"', "\\")
)
_ESCAPE_CHARS: tuple[str, ...] = ('"', "\\", "/", "b", "f", "n", "r", "t")
_DIGITS: tuple[str, ...] = tuple("0123456789")
_NONZERO_DIGITS: tuple[str, ...] = tuple("123456789")


@dataclass
class CharDFA:
    """Deterministic finite automaton over single characters with singular-chain compression."""

    start_state: int
    accept_states: set[int]
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    _singular_cache: dict[int, tuple[str, int]] = field(default_factory=dict, repr=False)

    @property
    def num_states(self) -> int:
        return len(self.transitions)

    def is_accepting(self, state: int) -> bool:
        return state in self.accept_states

    def step_char(self, state: int, ch: str) -> int | None:
        return self.transitions.get(state, {}).get(ch)

    def step_string(self, state: int, text: str) -> int | None:
        cur = state
        for ch in text:
            nxt = self.transitions.get(cur, {}).get(ch)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def get_singular_chain(self, state: int, max_len: int = 256) -> tuple[str, int]:
        """Follow consecutive deterministic (out-degree == 1, non-accepting) transitions.

        Returns ``(forced_literal, destination_state)``. If the current state has
        multiple valid outgoing characters or is accepting, returns ``("", state)``.
        """
        cached = self._singular_cache.get(state)
        if cached is not None:
            return cached

        chars: list[str] = []
        cur = state
        visited: set[int] = {cur}
        while len(chars) < max_len:
            if cur in self.accept_states:
                break
            edges = self.transitions.get(cur)
            if not edges or len(edges) != 1:
                break
            ch, nxt = next(iter(edges.items()))
            if nxt in visited:
                break
            chars.append(ch)
            visited.add(nxt)
            cur = nxt

        result = ("".join(chars), cur)
        self._singular_cache[state] = result
        return result


class _DFABuilder:
    """Stateful builder compiling JSON Schema ASTs into a deterministic CharDFA."""

    def __init__(self) -> None:
        self._next_id = 0
        self.transitions: dict[int, dict[str, int]] = {}

    def new_state(self) -> int:
        sid = self._next_id
        self._next_id += 1
        self.transitions[sid] = {}
        return sid

    def add_edge(self, src: int, ch: str, dst: int) -> None:
        existing = self.transitions[src].get(ch)
        if existing is not None and existing != dst:
            raise ValueError(
                f"Non-deterministic transition conflict at state {src} on char {ch!r}: "
                f"{existing} vs {dst}"
            )
        self.transitions[src][ch] = dst

    def add_literal(self, start: int, text: str, end: int | None = None) -> int:
        if not text:
            if end is not None and end != start:
                raise ValueError("Empty literal cannot bridge distinct states deterministically")
            return start
        cur = start
        for idx, ch in enumerate(text):
            if idx == len(text) - 1 and end is not None:
                nxt = end
            else:
                nxt = self.new_state()
            self.add_edge(cur, ch, nxt)
            cur = nxt
        return cur

    def compile_schema(self, schema: dict[str, Any], start: int, end: int) -> None:
        """Compile a JSON Schema node deterministically from ``start`` to ``end``."""
        if "enum" in schema:
            self._compile_enum(schema["enum"], start, end)
            return

        stype = schema.get("type", "string")
        if stype == "object":
            self._compile_object(schema, start, end)
        elif stype == "string":
            max_len = schema.get("maxLength")
            self._compile_string(start, end, max_length=int(max_len) if max_len is not None else None)
        elif stype == "integer":
            self._compile_integer(start, end)
        elif stype == "number":
            self._compile_number(start, end)
        elif stype == "boolean":
            self._compile_enum([True, False], start, end)
        elif stype == "null":
            self.add_literal(start, "null", end)
        elif stype == "array":
            self._compile_array(schema, start, end)
        else:
            raise ValueError(f"Unsupported JSON Schema type: {stype!r}")

    def _compile_enum(self, values: list[Any], start: int, end: int) -> None:
        """Compile enum values as a deterministic character prefix trie merging into ``end``."""
        literals = sorted({json.dumps(v, ensure_ascii=True) for v in values})
        if not literals:
            raise ValueError("Empty enum in JSON Schema")

        # Build trie nodes (excluding final character which directly links to ``end``)
        trie: dict[tuple[int, str], int] = {}
        for lit in literals:
            cur = start
            for idx, ch in enumerate(lit):
                if idx == len(lit) - 1:
                    self.add_edge(cur, ch, end)
                else:
                    key = (cur, ch)
                    nxt = trie.get(key)
                    if nxt is None:
                        nxt = self.new_state()
                        trie[key] = nxt
                        self.add_edge(cur, ch, nxt)
                    cur = nxt

    def _compile_string(self, start: int, end: int, max_length: int | None = None) -> None:
        if max_length is not None and max_length > 0:
            # Bounded deterministic string chain: guarantees termination within max_length chars!
            states = [self.new_state() for _ in range(max_length + 1)]
            self.add_edge(start, '"', states[0])
            for idx in range(max_length):
                st = states[idx]
                nxt = states[idx + 1]
                self.add_edge(st, '"', end)
                for ch in _SAFE_STRING_CHARS:
                    self.add_edge(st, ch, nxt)
                if idx + 2 <= max_length:
                    esc = self.new_state()
                    self.add_edge(st, "\\", esc)
                    for ch in _ESCAPE_CHARS:
                        self.add_edge(esc, ch, states[idx + 2])
            self.add_edge(states[max_length], '"', end)
            return

        body = self.new_state()
        esc = self.new_state()
        self.add_edge(start, '"', body)
        for ch in _SAFE_STRING_CHARS:
            self.add_edge(body, ch, body)
        self.add_edge(body, "\\", esc)
        for ch in _ESCAPE_CHARS:
            self.add_edge(esc, ch, body)
        self.add_edge(body, '"', end)

    def _compile_integer(self, start: int, end: int) -> None:
        """Compile canonical JSON integer for root-level values."""
        neg = self.new_state()
        self.add_edge(start, "-", neg)
        self.add_edge(start, "0", end)
        self.add_edge(neg, "0", end)
        for d in _NONZERO_DIGITS:
            self.add_edge(start, d, end)
            self.add_edge(neg, d, end)
        for d in _DIGITS:
            self.add_edge(end, d, end)

    def _compile_number(self, start: int, end: int) -> None:
        neg = self.new_state()
        zero_done = self.new_state()
        int_done = end
        dot = self.new_state()
        frac_done = end

        self.add_edge(start, "-", neg)
        self.add_edge(start, "0", zero_done)
        self.add_edge(neg, "0", zero_done)
        for d in _NONZERO_DIGITS:
            self.add_edge(start, d, int_done)
            self.add_edge(neg, d, int_done)
        for d in _DIGITS:
            self.add_edge(int_done, d, int_done)
        self.add_edge(zero_done, ".", dot)
        self.add_edge(int_done, ".", dot)
        for d in _DIGITS:
            self.add_edge(dot, d, frac_done)
            self.add_edge(frac_done, d, frac_done)

    def _compile_value_then_char(
        self,
        schema: dict[str, Any],
        start: int,
        follow_char: str,
        after_follow: int,
    ) -> None:
        """Compile ``<value><follow_char>`` deterministically with bounded numeric precision.

        Because JSON numbers have no closing quote, wiring ``follow_char`` (``,`` / ``}`` / ``]``)
        directly into bounded digit states ensures both strict determinism and finite termination.
        """
        stype = schema.get("type", "string")
        max_int_digits = int(schema.get("maxDigits", 6))

        if "enum" not in schema and stype == "integer":
            neg = self.new_state()
            zero_st = self.new_state()
            digit_chain = [self.new_state() for _ in range(max_int_digits)]
            self.add_edge(start, "-", neg)
            self.add_edge(start, "0", zero_st)
            self.add_edge(neg, "0", zero_st)
            for d in _NONZERO_DIGITS:
                self.add_edge(start, d, digit_chain[0])
                self.add_edge(neg, d, digit_chain[0])
            for idx in range(max_int_digits):
                self.add_edge(digit_chain[idx], follow_char, after_follow)
                if idx + 1 < max_int_digits:
                    for d in _DIGITS:
                        self.add_edge(digit_chain[idx], d, digit_chain[idx + 1])
            self.add_edge(zero_st, follow_char, after_follow)
            return

        if "enum" not in schema and stype == "number":
            neg = self.new_state()
            zero_st = self.new_state()
            digit_chain = [self.new_state() for _ in range(max_int_digits)]
            dot_st = self.new_state()
            frac_chain = [self.new_state() for _ in range(4)]

            self.add_edge(start, "-", neg)
            self.add_edge(start, "0", zero_st)
            self.add_edge(neg, "0", zero_st)
            for d in _NONZERO_DIGITS:
                self.add_edge(start, d, digit_chain[0])
                self.add_edge(neg, d, digit_chain[0])
            for idx in range(max_int_digits):
                self.add_edge(digit_chain[idx], ".", dot_st)
                self.add_edge(digit_chain[idx], follow_char, after_follow)
                if idx + 1 < max_int_digits:
                    for d in _DIGITS:
                        self.add_edge(digit_chain[idx], d, digit_chain[idx + 1])
            self.add_edge(zero_st, ".", dot_st)
            self.add_edge(zero_st, follow_char, after_follow)
            for d in _DIGITS:
                self.add_edge(dot_st, d, frac_chain[0])
            for idx in range(len(frac_chain)):
                self.add_edge(frac_chain[idx], follow_char, after_follow)
                if idx + 1 < len(frac_chain):
                    for d in _DIGITS:
                        self.add_edge(frac_chain[idx], d, frac_chain[idx + 1])
            return

        # All other JSON values (string, object, array, boolean, null, enum) are self-delimiting
        val_end = self.new_state()
        self.compile_schema(schema, start, val_end)
        self.add_edge(val_end, follow_char, after_follow)

    def _compile_object(self, schema: dict[str, Any], start: int, end: int) -> None:
        props: dict[str, dict[str, Any]] = schema.get("properties", {})
        if not props:
            self.add_literal(start, "{}", end)
            return

        # Canonical property order (required properties first, then remaining properties)
        required = list(schema.get("required", []))
        ordered_keys: list[str] = []
        for k in required:
            if k in props and k not in ordered_keys:
                ordered_keys.append(k)
        for k in props:
            if k not in ordered_keys:
                ordered_keys.append(k)

        cur = self.add_literal(start, "{")
        for idx, key in enumerate(ordered_keys):
            prop_schema = props[key]
            key_prefix = f'{json.dumps(key, ensure_ascii=True)}: '
            val_start = self.add_literal(cur, key_prefix)
            is_last = idx == len(ordered_keys) - 1
            if is_last:
                self._compile_value_then_char(prop_schema, val_start, "}", end)
            else:
                after_comma = self.new_state()
                self._compile_value_then_char(prop_schema, val_start, ",", after_comma)
                cur = self.add_literal(after_comma, " ")

    def _compile_array(self, schema: dict[str, Any], start: int, end: int) -> None:
        item_schema = schema.get("items", {"type": "string"})
        max_items = int(schema.get("maxItems", 4))
        open_st = self.new_state()
        self.add_edge(start, "[", open_st)
        # Allow empty array []
        self.add_edge(open_st, "]", end)

        # Unroll deterministic item slots up to max_items (clean, zero ambiguity for numbers too)
        if max_items <= 0:
            return
        # For non-empty array, compile 1..max_items cleanly:
        # Only strings/enums/booleans/objects have distinct first chars from ']'
        # (and numbers start with '-' or '0'-'9', also disjoint from ']')
        cur = open_st
        for idx in range(max_items):
            if idx == max_items - 1:
                self._compile_value_then_char(item_schema, cur, "]", end)
            else:
                after_val = self.new_state()
                # If numeric item, we can close with ']' OR continue with ','
                if "enum" not in item_schema and item_schema.get("type") in ("integer", "number"):
                    neg = self.new_state()
                    zero_st = self.new_state()
                    digits_st = self.new_state()
                    self.add_edge(cur, "-", neg)
                    self.add_edge(cur, "0", zero_st)
                    self.add_edge(neg, "0", zero_st)
                    for d in _NONZERO_DIGITS:
                        self.add_edge(cur, d, digits_st)
                        self.add_edge(neg, d, digits_st)
                    for d in _DIGITS:
                        self.add_edge(digits_st, d, digits_st)
                    self.add_edge(zero_st, "]", end)
                    self.add_edge(digits_st, "]", end)
                    self.add_edge(zero_st, ",", after_val)
                    self.add_edge(digits_st, ",", after_val)
                    if item_schema.get("type") == "number":
                        dot_st = self.new_state()
                        frac_st = self.new_state()
                        self.add_edge(zero_st, ".", dot_st)
                        self.add_edge(digits_st, ".", dot_st)
                        for d in _DIGITS:
                            self.add_edge(dot_st, d, frac_st)
                            self.add_edge(frac_st, d, frac_st)
                        self.add_edge(frac_st, "]", end)
                        self.add_edge(frac_st, ",", after_val)
                else:
                    val_end = self.new_state()
                    self.compile_schema(item_schema, cur, val_end)
                    self.add_edge(val_end, "]", end)
                    self.add_edge(val_end, ",", after_val)
                cur = self.add_literal(after_val, " ")


def compile_json_schema_to_dfa(schema: dict[str, Any]) -> CharDFA:
    """Compile a JSON Schema dict into a deterministic ``CharDFA``."""
    builder = _DFABuilder()
    start = builder.new_state()
    end = builder.new_state()
    builder.compile_schema(schema, start, end)
    return CharDFA(
        start_state=start,
        accept_states={end},
        transitions=builder.transitions,
    )
