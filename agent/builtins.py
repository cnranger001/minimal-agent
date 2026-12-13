"""Tiny built-in tools so the loop is real even without extra plugins.

`calc` evaluates arithmetic via the AST — it never calls Python `eval`
on the model's string, so the model cannot run arbitrary code.
"""

from __future__ import annotations

import ast
import operator
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from agent.tools import ToolContext, ToolRegistry

# Default zone matches the owner's local time (Asia/Shanghai, UTC+8).
DEFAULT_TIMEZONE = "Asia/Shanghai"

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def register_builtin_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="get_time",
        description="Return the current local time. Optional IANA timezone, default Asia/Shanghai.",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone name, e.g. 'UTC' or 'America/New_York'.",
                },
            },
            "additionalProperties": False,
        },
        handler=_get_time,
    )
    registry.register(
        name="calc",
        description=(
            "Evaluate a sandboxed arithmetic expression: + - * / // % **, "
            "parentheses, and numbers only. No variables or function calls."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "For example '2 + 3 * 4'."},
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        handler=_calc,
    )


def _get_time(ctx: ToolContext, timezone: str = DEFAULT_TIMEZONE) -> str:
    now = datetime.now(ZoneInfo(timezone))
    return f"{now.isoformat(timespec='seconds')} ({timezone})"


def _calc(ctx: ToolContext, expression: str) -> str:
    return str(_safe_eval(expression))


def _safe_eval(expression: str) -> int | float:
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 32:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError(f"unsupported expression: {type(node).__name__}")
