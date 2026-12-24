"""Sandboxed Agent Tool Registry with AST-validated Python math, read-only SQLite, and doc search.

Each tool exposes:
- Strict JSON Schema for ``ConstrainedDecoder`` tool-call generation
- Expected latency prior (used for cold-start KV lease initialization)
- Safe sandboxed async execution with hard timeout protection
"""

from __future__ import annotations

import ast
import asyncio
import math
import operator
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCallResult:
    """Structured result returned from a sandboxed tool execution."""

    tool_name: str
    ok: bool
    output: str
    elapsed_ms: float
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolDefinition:
    """Declarative specification of an agent-callable tool."""

    name: str
    description: str
    arg_schema: dict[str, Any]
    expected_rtt_ms: float
    handler: Callable[[dict[str, Any]], Awaitable[str]]
    timeout_s: float = 5.0


# ------------------------------------------------------------------
# Safe AST-Whitelisted Python Math/Expression Sandbox
# ------------------------------------------------------------------
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}
_ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def safe_eval_math_expr(expr: str) -> float | int:
    """Evaluate an arithmetic expression via strict AST whitelisting.

    Explicitly blocks imports, attribute access, dunder traversal, lambdas,
    comprehensions, and exponentiation DoS (``a ** b`` with ``|b| > 100``).
    """
    if len(expr) > 256:
        raise ValueError("Expression exceeds maximum safe length (256 chars)")
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _ALLOWED_CONSTS:
                return _ALLOWED_CONSTS[node.id]
            raise ValueError(f"Disallowed identifier: {node.id!r}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent exceeds safe sandbox limit (100)")
            return _ALLOWED_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.List):
            if len(node.elts) > 64:
                raise ValueError("List literal too large")
            return [_eval(elt) for elt in node.elts]
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
                raise ValueError("Disallowed function call in sandbox")
            if node.keywords:
                raise ValueError("Keyword arguments disallowed in math sandbox")
            args = [_eval(a) for a in node.args]
            return _ALLOWED_FUNCS[node.func.id](*args)
        raise ValueError(f"Disallowed AST node in sandbox: {type(node).__name__}")

    return _eval(tree)


# ------------------------------------------------------------------
# Read-only In-Memory SQLite Telemetry Knowledge Base
# ------------------------------------------------------------------
def _init_readonly_telemetry_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE gpu_profiles (
            gpu TEXT PRIMARY KEY,
            hbm_gb REAL,
            pcie_gbps REAL,
            prefill_tok_s REAL,
            cost_per_hr REAL
        )
        """
    )
    cur.executemany(
        "INSERT INTO gpu_profiles VALUES (?, ?, ?, ?, ?)",
        [
            ("T4", 16.0, 11.5, 4200.0, 0.35),
            ("L4", 24.0, 22.0, 12500.0, 0.80),
            ("A100-80G", 80.0, 25.0, 16000.0, 2.20),
            ("H100-80G", 80.0, 50.0, 38000.0, 3.80),
            ("RTX-5070Ti", 16.0, 24.0, 15000.0, 0.55),
        ],
    )
    cur.execute(
        """
        CREATE TABLE model_kv_specs (
            model TEXT PRIMARY KEY,
            num_layers INTEGER,
            num_kv_heads INTEGER,
            head_dim INTEGER,
            kv_bytes_per_tok_fp16 INTEGER
        )
        """
    )
    cur.executemany(
        "INSERT INTO model_kv_specs VALUES (?, ?, ?, ?, ?)",
        [
            ("Qwen2.5-1.5B", 28, 2, 128, 28672),
            ("Qwen2.5-3B", 36, 2, 128, 36864),
            ("Qwen2.5-7B", 28, 4, 128, 57344),
            ("Qwen2.5-32B", 64, 8, 128, 262144),
        ],
    )
    conn.commit()
    return conn


_DOCS_CORPUS: list[dict[str, str]] = [
    {
        "id": "kv-lease",
        "title": "Tool-RTT-Aware Tiered KV Leasing",
        "body": (
            "Kestrel models each tool's empirical RTT distribution online and chooses "
            "between PIN_HBM, OFFLOAD_AND_PREFETCH to pinned host DRAM, and EVICT_AND_RECOMPUTE "
            "using marginal HBM pressure and PCIe DMA bandwidth."
        ),
    },
    {
        "id": "dag-sched",
        "title": "Critical-Path & Join-Barrier Agent DAG Scheduling",
        "body": (
            "Parallel fan-out agent branches suffer straggler amplification under FCFS. "
            "Kestrel boosts branches approaching a join barrier and aligns batch admission "
            "with warm HBM prefix locality."
        ),
    },
    {
        "id": "fsm-jump",
        "title": "Compressed FSM Jump-Forward Constrained Decoding",
        "body": (
            "Structured JSON tool calls contain 35-55% deterministic syntax boilerplate. "
            "Kestrel compiles JSON Schemas into a character DFA and fast-forwards singular "
            "literal spans in a single chunked prefill advance."
        ),
    },
    {
        "id": "bon-prune",
        "title": "Verifier-Guided Speculative Branch Pruning",
        "body": (
            "During Best-of-N and Tree-of-Thought inference, Kestrel prunes dominated "
            "trajectories mid-flight via step verifier score margins and immediately "
            "reclaims their HBM KV cache blocks and cancels pending tool waits."
        ),
    },
    {
        "id": "prefix-router",
        "title": "Multi-Worker Prefix-Affinity & Load-Aware Routing",
        "body": (
            "Kestrel's control-plane router minimizes QueueWait + Prefill(miss) + DMA(host) "
            "+ OverloadPenalty across workers, keeping >90% cache affinity under normal load "
            "and breaking affinity automatically when a worker saturates."
        ),
    },
]


class ToolRegistry:
    """Registry and safe async execution harness for Agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def build_tool_call_schema(self, tool_names: list[str] | None = None) -> dict[str, Any]:
        """Build a canonical JSON Schema for ``ConstrainedDecoder`` tool invocation."""
        names = tool_names or sorted(self._tools.keys())
        return {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": names},
                "arguments": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "timeout_ms": {"type": "integer"},
                    },
                    "required": ["query", "timeout_ms"],
                },
            },
            "required": ["tool", "arguments"],
        }

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolCallResult:
        """Execute a registered tool with timeout enforcement and wall-clock RTT measurement."""
        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolCallResult(
                tool_name=tool_name,
                ok=False,
                output="",
                elapsed_ms=0.0,
                error=f"Unknown tool: {tool_name!r}",
            )
        t0 = time.perf_counter()
        try:
            output = await asyncio.wait_for(tool.handler(arguments), timeout=tool.timeout_s)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ToolCallResult(
                tool_name=tool_name,
                ok=True,
                output=output,
                elapsed_ms=elapsed_ms,
            )
        except TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ToolCallResult(
                tool_name=tool_name,
                ok=False,
                output="",
                elapsed_ms=elapsed_ms,
                error=f"Tool {tool_name!r} timed out after {tool.timeout_s}s",
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ToolCallResult(
                tool_name=tool_name,
                ok=False,
                output="",
                elapsed_ms=elapsed_ms,
                error=str(exc),
            )


def build_default_tool_registry(*, simulated_io_scale: float = 1.0) -> ToolRegistry:
    """Create Kestrel's default sandboxed tool suite covering fast, medium, and slow RTT profiles."""
    reg = ToolRegistry()
    db_conn = _init_readonly_telemetry_db()

    async def _python_math(args: dict[str, Any]) -> str:
        expr = str(args.get("query") or args.get("expression") or "1+1")
        if simulated_io_scale > 0:
            await asyncio.sleep(0.025 * simulated_io_scale)
        res = safe_eval_math_expr(expr)
        return f"result={res}"

    async def _sql_query(args: dict[str, Any]) -> str:
        sql = str(args.get("query") or args.get("sql") or "SELECT gpu, pcie_gbps FROM gpu_profiles").strip()
        # Strict read-only guard: only single SELECT queries allowed
        if not re.match(r"^SELECT\b", sql, flags=re.IGNORECASE) or ";" in sql.rstrip(";"):
            raise ValueError("Read-only SQL sandbox only permits single SELECT statements")
        forbidden = re.search(
            r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|ATTACH|DETACH|PRAGMA|CREATE)\b",
            sql,
            flags=re.IGNORECASE,
        )
        if forbidden:
            raise ValueError(f"Disallowed SQL keyword: {forbidden.group(1)}")
        if simulated_io_scale > 0:
            await asyncio.sleep(0.08 * simulated_io_scale)
        cur = db_conn.execute(sql.rstrip(";"))
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchall()[:20]
        return f"columns={cols}; rows={rows}"

    async def _doc_search(args: dict[str, Any]) -> str:
        query = str(args.get("query") or "kv lease").lower()
        terms = [t for t in re.findall(r"[a-z0-9]+", query) if len(t) >= 2]
        if simulated_io_scale > 0:
            await asyncio.sleep(0.18 * simulated_io_scale)
        scored: list[tuple[int, dict[str, str]]] = []
        for doc in _DOCS_CORPUS:
            haystack = f"{doc['title']} {doc['body']}".lower()
            score = sum(haystack.count(t) for t in terms)
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [d for s, d in scored[:2] if s > 0] or [_DOCS_CORPUS[0]]
        return " | ".join(f"[{d['id']}] {d['title']}: {d['body']}" for d in top)

    async def _sandbox_test_runner(args: dict[str, Any]) -> str:
        target = str(args.get("query") or "unit_suite")
        # Medium-slow sandbox execution (~450ms scaled) triggers OFFLOAD_AND_PREFETCH
        if simulated_io_scale > 0:
            await asyncio.sleep(0.45 * simulated_io_scale)
        return f"pytest({target}): 12 passed, 0 failed in 0.42s"

    reg.register(
        ToolDefinition(
            name="python_math",
            description="AST-sandboxed arithmetic & math evaluator (fast ~25ms RTT -> PIN_HBM)",
            arg_schema={"query": "string"},
            expected_rtt_ms=25.0,
            handler=_python_math,
        )
    )
    reg.register(
        ToolDefinition(
            name="sql_query",
            description="Read-only SQLite GPU/benchmark telemetry query (~80ms RTT)",
            arg_schema={"query": "string"},
            expected_rtt_ms=80.0,
            handler=_sql_query,
        )
    )
    reg.register(
        ToolDefinition(
            name="doc_search",
            description="Keyword search over AI Infra architecture docs (~180ms RTT)",
            arg_schema={"query": "string"},
            expected_rtt_ms=180.0,
            handler=_doc_search,
        )
    )
    reg.register(
        ToolDefinition(
            name="sandbox_test",
            description="Isolated code test runner (~450ms–1800ms RTT -> OFFLOAD_AND_PREFETCH)",
            arg_schema={"query": "string"},
            expected_rtt_ms=900.0,
            handler=_sandbox_test_runner,
        )
    )
    return reg
