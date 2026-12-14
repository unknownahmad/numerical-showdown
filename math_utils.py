"""Restricted AST-based mathematical expression parser and evaluation helpers."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable


class ExpressionError(ValueError):
    """Raised when a mathematical expression is syntactically invalid or unsafe."""


ALLOWED_FUNCS: dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
}

ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    *tuple(_BIN_OPS.keys()),
    *tuple(_UNARY_OPS.keys()),
)


def validate_expression(func_str: str) -> ast.Expression:
    """Validate and parse a mathematical expression string into an AST."""
    if not isinstance(func_str, str) or not func_str.strip():
        raise ExpressionError("Please enter a mathematical expression for f(x).")

    cleaned = func_str.strip()
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Invalid syntax in f(x): {exc.msg}.") from exc

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ExpressionError(
                f"Unsupported expression construct: {type(node).__name__}."
            )
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ExpressionError("Only real numeric constants are allowed in f(x).")
            if not math.isfinite(float(node.value)):
                raise ExpressionError("Numeric constants in f(x) must be finite.")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                raise ExpressionError(
                    f"Only functions {sorted(ALLOWED_FUNCS)} may be called."
                )
            if node.keywords or len(node.args) != 1:
                raise ExpressionError(
                    f"Function '{node.func.id}' requires exactly 1 positional argument."
                )
        if isinstance(node, ast.Name):
            if node.id != "x" and node.id not in ALLOWED_FUNCS and node.id not in ALLOWED_CONSTS:
                raise ExpressionError(
                    f"Unknown identifier '{node.id}'. Allowed: x, pi, e, and {sorted(ALLOWED_FUNCS)}."
                )

    call_func_nodes = {
        node.func for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ALLOWED_FUNCS and node not in call_func_nodes:
            raise ExpressionError(
                f"Function '{node.id}' must be called with parentheses, e.g. {node.id}(x)."
            )

    return tree


def _eval_node(node: ast.AST, x_val: float) -> float:
    """Recursively evaluate a validated AST node at scalar x_val."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, x_val)

    if isinstance(node, ast.Constant):
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id == "x":
            return x_val
        if node.id in ALLOWED_CONSTS:
            return ALLOWED_CONSTS[node.id]
        raise ExpressionError(f"Unknown identifier '{node.id}'.")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS[type(node.op)]
        val = op_fn(_eval_node(node.operand, x_val))
        if not math.isfinite(val):
            raise ValueError("Unary operation produced a non-finite value.")
        return float(val)

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, x_val)
        right = _eval_node(node.right, x_val)
        op_type = type(node.op)

        if op_type in (ast.Div, ast.Mod) and right == 0.0:
            raise ZeroDivisionError("Division by zero.")

        result = _BIN_OPS[op_type](left, right)
        if isinstance(result, complex):
            raise ValueError("Operation produced a complex number.")
        result_f = float(result)
        if not math.isfinite(result_f):
            raise ValueError("Operation produced a non-finite value.")
        return result_f

    if isinstance(node, ast.Call):
        func_name = node.func.id  # type: ignore[attr-defined]
        arg_val = _eval_node(node.args[0], x_val)
        result = ALLOWED_FUNCS[func_name](arg_val)
        result_f = float(result)
        if not math.isfinite(result_f):
            raise ValueError(f"{func_name}({arg_val}) produced a non-finite value.")
        return result_f

    raise ExpressionError(f"Unsupported AST node: {type(node).__name__}.")


def parse_function(func_str: str) -> Callable[[float], float]:
    """Parse a restricted mathematical expression into a callable f(x)."""
    tree = validate_expression(func_str)

    def _evaluated(x_val: float) -> float:
        if isinstance(x_val, bool) or isinstance(x_val, complex):
            raise ValueError("Input x must be a real finite number.")
        x_f = float(x_val)
        if not math.isfinite(x_f):
            raise ValueError("Input x must be a finite real number.")
        return _eval_node(tree, x_f)

    return _evaluated


def safe_evaluate(f: Callable[[float], Any], x: float) -> tuple[float | None, str | None]:
    """Evaluate f(x) safely, returning (value, None) or (None, error_message)."""
    if isinstance(x, bool) or isinstance(x, complex):
        return None, "Input x must be a finite real number."
    try:
        x_f = float(x)
    except (TypeError, ValueError):
        return None, "Input x must be a finite real number."
    if not math.isfinite(x_f):
        return None, "Input x must be a finite real number."

    try:
        raw = f(x_f)
    except ZeroDivisionError:
        return None, f"Division by zero at x = {x_f:.6g}."
    except OverflowError:
        return None, f"Numeric overflow at x = {x_f:.6g}."
    except ValueError as exc:
        return None, f"Domain error at x = {x_f:.6g}: {exc}"
    except Exception as exc:
        return None, f"Evaluation error at x = {x_f:.6g}: {exc}"

    if isinstance(raw, bool) or isinstance(raw, complex):
        return None, f"Function produced a complex or non-numeric value at x = {x_f:.6g}."

    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, f"Function produced a non-numeric value at x = {x_f:.6g}."

    if not math.isfinite(val):
        return None, f"Function produced a non-finite value (NaN/Inf) at x = {x_f:.6g}."

    return val, None


def get_derivative(f: Callable[[float], Any], x: float, h: float = 1e-7) -> float:
    """Compute central finite-difference derivative with domain and finiteness checks."""
    if isinstance(x, bool) or isinstance(x, complex):
        raise ValueError("Input x must be a finite real number.")
    x_f = float(x)
    h_f = float(h)
    if not math.isfinite(x_f) or not math.isfinite(h_f) or h_f <= 0:
        raise ValueError("Derivative requires finite x and step h > 0.")

    f_plus, err_plus = safe_evaluate(f, x_f + h_f)
    if f_plus is None:
        raise ValueError(f"Derivative undefined near x = {x_f:.6g}: {err_plus}")

    f_minus, err_minus = safe_evaluate(f, x_f - h_f)
    if f_minus is None:
        raise ValueError(f"Derivative undefined near x = {x_f:.6g}: {err_minus}")

    deriv = (f_plus - f_minus) / (2.0 * h_f)
    if not math.isfinite(deriv):
        raise ValueError(f"Derivative is non-finite at x = {x_f:.6g}.")
    return deriv
