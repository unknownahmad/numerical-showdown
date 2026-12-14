"""Streamlit web dashboard for The Numerical Showdown."""

from __future__ import annotations

import ast
import html
import math
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from math_utils import parse_function
from solvers import bisection, fixed_point, newton, secant

# ══════════════════════════════════════════════════════
#  THEME — Deep Navy + Neon Violet/Mint/Coral Palette
# ══════════════════════════════════════════════════════
BG = "#09090f"
PANEL = "#0f0f1a"
CARD = "#13131f"
CARD2 = "#1a1a2e"
BORDER = "#252540"
BORDER2 = "#3a3a60"

ACCENT = "#a78bfa"
ACCENT2 = "#34d399"
ACCENT3 = "#f472b6"

SUCCESS = "#34d399"
WARNING = "#fbbf24"
DANGER = "#f87171"
INFO = "#60a5fa"

TEXT = "#f1f0ff"
TEXT_MUT = "#8c8bae"
TEXT_DIM = "#525174"

METHODS_ORDER = ["Bisection", "Newton", "Secant", "Fixed-Point"]

METHOD_COLORS = {
    "Bisection": "#a78bfa",
    "Newton": "#34d399",
    "Secant": "#f472b6",
    "Fixed-Point": "#fbbf24",
}

PRESET_FUNCTIONS = [
    ("① x³ − x − 2", "x**3 - x - 2", -2.0, 2.0, 1.0, 1.5, "1e-6", -0.2, "ALL PASS"),
    ("② cos(x) − x", "cos(x) - x", 0.0, 2.0, 0.7, 1.0, "1e-6", -0.5, "ALL PASS"),
    ("③ eˣ − 3x", "exp(x) - 3*x", 0.0, 2.0, 1.0, 1.5, "1e-6", 0.5, "FP FAILS"),
    ("④ x² − 2x − 3", "x**2 - 2*x - 3", -1.0, 0.0, -0.5, -0.2, "1e-6", 0.8, "FP FAILS"),
    ("⑤ x³ (triple root)", "x**3", 0.5, 2.0, 0.5, 0.8, "1e-6", -0.3, "BIS FAILS"),
    ("⑥ log(x) − 1", "log(x) - 1", -1.0, 4.0, 2.5, 3.0, "1e-6", 0.3, "BIS+FP FAIL"),
]

PRESET_MAP = {p[0]: p for p in PRESET_FUNCTIONS}

PRESET_NOTES_COLOR = {
    "ALL PASS": SUCCESS,
    "FP FAILS": WARNING,
    "BIS FAILS": DANGER,
    "BIS+FP FAIL": DANGER,
}

ALLOWED_FUNCS = {"sin", "cos", "tan", "exp", "log", "sqrt"}
ALLOWED_CONSTS = {"x", "pi", "e"}
ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.UAdd,
    ast.USub,
    ast.Load,
)


# ══════════════════════════════════════════════════════
#  VALIDATION & SAFE SOLVER ENGINE
# ══════════════════════════════════════════════════════

def validate_expression(expr: str) -> tuple[bool, str]:
    """Validate mathematical syntax and restrict symbols to safe math operations."""
    cleaned = expr.strip()
    if not cleaned:
        return False, "Please enter a mathematical expression for f(x)."

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        return False, f"Invalid syntax in f(x): {exc.msg}."

    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            return False, f"Unsupported expression construct: {type(node).__name__}."
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return False, "Only numeric constants are allowed in f(x)."
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                return False, f"Only functions {sorted(ALLOWED_FUNCS)} may be called."
            if node.keywords or len(node.args) != 1:
                return False, f"Function '{node.func.id}' requires exactly 1 positional argument."
        if isinstance(node, ast.Name):
            if node.id not in ALLOWED_FUNCS and node.id not in ALLOWED_CONSTS:
                return (
                    False,
                    f"Unknown identifier '{node.id}'. Allowed: x, pi, e, and {sorted(ALLOWED_FUNCS)}.",
                )

    call_func_nodes = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ALLOWED_FUNCS and node not in call_func_nodes:
            return False, f"Function '{node.id}' must be called with parentheses, e.g. {node.id}(x)."

    return True, ""


def validate_inputs(
    expr: str,
    a: float,
    b: float,
    x0: float,
    x1: float,
    eps_str: str,
    alpha: float,
    max_iter: int,
    selected_methods: list[str],
) -> tuple[bool, str, dict[str, Any]]:
    """Validate all user inputs before running numerical solvers."""
    ok, msg = validate_expression(expr)
    if not ok:
        return False, msg, {}

    try:
        eps = float(str(eps_str).strip())
    except ValueError:
        return False, "Tolerance ε must be a valid number (for example, 1e-6).", {}

    if not math.isfinite(eps) or eps <= 0:
        return False, "Tolerance ε must be a finite positive number (> 0).", {}

    numeric_params = {"a": a, "b": b, "x₀": x0, "x₁": x1, "α": alpha}
    for name, val in numeric_params.items():
        if not math.isfinite(float(val)):
            return False, f"Parameter '{name}' must be a finite number.", {}

    if int(max_iter) < 1:
        return False, "Maximum iterations must be at least 1.", {}

    if not selected_methods:
        return False, "Select at least one numerical method to run.", {}

    try:
        f = parse_function(expr.strip())
    except Exception as exc:
        return False, f"Could not compile f(x): {exc}", {}

    return True, "", {
        "expr": expr.strip(),
        "f": f,
        "a": float(a),
        "b": float(b),
        "x0": float(x0),
        "x1": float(x1),
        "eps": eps,
        "alpha": float(alpha),
        "max_iter": int(max_iter),
        "selected_methods": list(selected_methods),
    }


def _safe_eval(f: Callable[[float], Any], x: float) -> float | None:
    """Evaluate f(x) safely, returning None on domain, overflow, or non-finite values."""
    try:
        with np.errstate(all="ignore"):
            val = f(float(x))
        if isinstance(val, complex):
            return None
        val_f = float(val)
        return val_f if math.isfinite(val_f) else None
    except Exception:
        return None


def _fail_result(method: str, reason: str, elapsed_ms: float = 0.0) -> dict[str, Any]:
    return {
        "method": method,
        "converged": False,
        "status": "Failed",
        "reason": reason,
        "root": None,
        "residual": None,
        "iters": 0,
        "history": [],
        "t_history": [],
        "elapsed_ms": elapsed_ms,
    }


def run_method_safe(
    method: str,
    f: Callable[[float], Any],
    a: float,
    b: float,
    x0: float,
    x1: float,
    eps: float,
    alpha: float,
    max_iter: int,
) -> dict[str, Any]:
    """Run one solver from solvers.py with precondition guards and strict convergence checks."""
    # Precondition checks prevent silent NaN bypasses or runtime errors in solvers.py
    if method == "Bisection":
        if a >= b:
            return _fail_result(method, "Invalid bracket: require a < b.")
        fa = _safe_eval(f, a)
        fb = _safe_eval(f, b)
        if fa is None or fb is None:
            return _fail_result(method, "Domain error: f(a) or f(b) is undefined or non-finite.")
        if fa * fb >= 0:
            return _fail_result(method, "No sign change on [a, b] (f(a)·f(b) ≥ 0).")
        if (b - a) / 2.0 <= eps:
            return _fail_result(method, "Initial half-width (b − a)/2 is already ≤ ε.")
    elif method == "Secant":
        if x0 == x1:
            return _fail_result(method, "Initial guesses x₀ and x₁ must be distinct.")
    elif method == "Fixed-Point":
        if alpha == 0.0:
            return _fail_result(method, "Relaxation parameter α cannot be 0.")

    runners = {
        "Bisection": lambda: bisection(f, a, b, eps, max_iter),
        "Newton": lambda: newton(f, x0, eps, max_iter),
        "Secant": lambda: secant(f, x0, x1, eps, max_iter),
        "Fixed-Point": lambda: fixed_point(f, x0, alpha, eps, max_iter),
    }

    t0 = time.perf_counter()
    try:
        with np.errstate(all="ignore"):
            root, iters, history, t_history = runners[method]()
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _fail_result(method, f"Evaluation error: {exc}", elapsed_ms)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Strict post-run verification: never treat divergence, early break, or max_iter exit as success
    if root is None or isinstance(root, complex):
        return _fail_result(method, "Did not converge.", elapsed_ms)

    try:
        root_f = float(root)
    except (TypeError, ValueError):
        return _fail_result(method, "Returned non-numeric root.", elapsed_ms)

    if not math.isfinite(root_f):
        return _fail_result(method, "Diverged to a non-finite value.", elapsed_ms)

    if not history:
        return _fail_result(
            method,
            "Stopped before completing an iteration (near-zero derivative or flat slope).",
            elapsed_ms,
        )

    if method in ("Newton", "Secant") and len(history) != iters:
        return _fail_result(
            method,
            "Stopped early due to near-zero derivative or flat secant slope.",
            elapsed_ms,
        )

    last_err = history[-1]
    if not isinstance(last_err, (int, float, np.floating)) or not math.isfinite(float(last_err)):
        return _fail_result(method, "Step error became undefined / non-finite.", elapsed_ms)

    if method == "Bisection":
        converged = (float(last_err) / 2.0) <= eps
    else:
        converged = float(last_err) < eps

    if not converged:
        return _fail_result(
            method,
            f"Did not reach tolerance ε = {eps:.1e} within {max_iter} iterations.",
            elapsed_ms,
        )

    f_root = _safe_eval(f, root_f)
    if f_root is None:
        return _fail_result(method, "Residual f(root) is undefined or non-finite.", elapsed_ms)

    residual = abs(f_root)
    return {
        "method": method,
        "converged": True,
        "status": "Converged",
        "reason": "",
        "root": root_f,
        "residual": residual,
        "iters": int(iters),
        "history": [float(h) for h in history],
        "t_history": [float(t) for t in t_history],
        "elapsed_ms": elapsed_ms,
    }


def run_benchmark(params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Run all selected methods in order and return structured results."""
    results: dict[str, dict[str, Any]] = {}
    for method in METHODS_ORDER:
        if method not in params["selected_methods"]:
            continue
        results[method] = run_method_safe(
            method=method,
            f=params["f"],
            a=params["a"],
            b=params["b"],
            x0=params["x0"],
            x1=params["x1"],
            eps=params["eps"],
            alpha=params["alpha"],
            max_iter=params["max_iter"],
        )
    return results


def generate_recommendation(
    f: Callable[[float], Any],
    results: dict[str, dict[str, Any]],
    a: float,
    b: float,
) -> dict[str, Any]:
    """Recommend the best method using the original smoothness + convergence heuristic."""
    successful = {m: r for m, r in results.items() if r["converged"]}
    failed = {m: r for m, r in results.items() if not r["converged"]}

    if not successful:
        return {
            "best": None,
            "smooth": None,
            "reason": "All selected methods failed to converge. Adjust the interval [a, b], initial guesses, or relaxation factor α.",
            "failed": failed,
        }

    lo = min(a, b, -2.0)
    hi = max(a, b, 2.0)
    xs_check = np.linspace(lo, hi, 50)
    diffs: list[float] = []
    for xi in xs_check:
        f_plus = _safe_eval(f, float(xi) + 1e-5)
        f_minus = _safe_eval(f, float(xi) - 1e-5)
        if f_plus is not None and f_minus is not None:
            diffs.append(abs((f_plus - f_minus) / 2e-5))

    smooth = (float(np.std(diffs)) < 5.0) if diffs else True

    if smooth and "Newton" in successful:
        best = "Newton"
        reason = (
            "f(x) appears smooth and differentiable — Newton-Raphson's quadratic "
            "convergence makes it the optimal choice here."
        )
    elif "Secant" in successful:
        best = "Secant"
        reason = (
            "f(x) may exhibit steeper variation or Newton did not converge — Secant "
            "avoids derivative evaluation while achieving superlinear convergence."
        )
    elif "Bisection" in successful:
        best = "Bisection"
        reason = (
            "Bisection is the safest fallback here: guaranteed linear convergence "
            "whenever a valid sign-changing bracket [a, b] is provided."
        )
    else:
        best = min(successful, key=lambda m: (successful[m]["iters"], successful[m]["elapsed_ms"]))
        reason = "Chosen by fewest iterations among converging methods."

    return {
        "best": best,
        "smooth": smooth,
        "reason": reason,
        "failed": failed,
    }


# ══════════════════════════════════════════════════════
#  PLOTLY VISUALIZATIONS
# ══════════════════════════════════════════════════════

def _base_plotly_layout(title: str, xaxis_title: str, yaxis_title: str) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"color": TEXT, "size": 15, "family": "monospace"}},
        "paper_bgcolor": PANEL,
        "plot_bgcolor": CARD,
        "font": {"color": TEXT_MUT, "family": "monospace", "size": 12},
        "xaxis": {
            "title": xaxis_title,
            "gridcolor": BORDER,
            "zerolinecolor": BORDER2,
            "linecolor": BORDER2,
            "tickfont": {"color": TEXT_MUT},
        },
        "yaxis": {
            "title": yaxis_title,
            "gridcolor": BORDER,
            "zerolinecolor": BORDER2,
            "linecolor": BORDER2,
            "tickfont": {"color": TEXT_MUT},
        },
        "legend": {
            "bgcolor": "rgba(26, 26, 46, 0.85)",
            "bordercolor": BORDER2,
            "borderwidth": 1,
            "font": {"color": TEXT, "size": 11},
        },
        "margin": {"l": 55, "r": 24, "t": 52, "b": 50},
        "hovermode": "closest",
    }


def build_convergence_iter_chart(results: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot log10(error) vs iteration number for converged methods."""
    fig = go.Figure()
    for method, res in results.items():
        if not res["converged"] or not res["history"]:
            continue
        safe = [h for h in res["history"] if h > 0]
        if not safe:
            continue
        log_err = np.log10(safe)
        iters = list(range(1, len(log_err) + 1))
        col = METHOD_COLORS[method]
        fig.add_trace(
            go.Scatter(
                x=iters,
                y=log_err,
                mode="lines+markers",
                name=method,
                line={"color": col, "width": 2.5},
                marker={"size": 6, "color": col},
                customdata=safe,
                hovertemplate=(
                    f"<b>{method}</b><br>"
                    "Iteration: %{x}<br>"
                    "log₁₀(error): %{y:.3f}<br>"
                    "Error: %{customdata:.3e}<extra></extra>"
                ),
            )
        )
    fig.update_layout(**_base_plotly_layout("Error vs Iterations", "Iteration #", "log₁₀(error)"))
    return fig


def build_convergence_time_chart(results: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot log10(error) vs cumulative execution time (ms) for converged methods."""
    fig = go.Figure()
    for method, res in results.items():
        if not res["converged"] or not res["history"]:
            continue
        safe = [h for h in res["history"] if h > 0]
        if not safe:
            continue
        log_err = np.log10(safe)
        times = res["t_history"][: len(log_err)]
        col = METHOD_COLORS[method]
        fig.add_trace(
            go.Scatter(
                x=times,
                y=log_err,
                mode="lines+markers",
                name=method,
                line={"color": col, "width": 2.5},
                marker={"size": 6, "symbol": "square", "color": col},
                customdata=safe,
                hovertemplate=(
                    f"<b>{method}</b><br>"
                    "Time: %{x:.4f} ms<br>"
                    "log₁₀(error): %{y:.3f}<br>"
                    "Error: %{customdata:.3e}<extra></extra>"
                ),
            )
        )
    fig.update_layout(**_base_plotly_layout("Error vs Time (ms)", "Elapsed Time (ms)", "log₁₀(error)"))
    return fig


def build_function_chart(
    f: Callable[[float], Any],
    results: dict[str, dict[str, Any]],
    a: float,
    b: float,
) -> tuple[go.Figure, bool]:
    """Plot f(x) over the bracket region and overlay converged root estimates."""
    fig = go.Figure()

    lo_x = min(a, b)
    hi_x = max(a, b)
    found_roots = [r["root"] for r in results.values() if r["converged"] and r["root"] is not None]
    if found_roots:
        lo_x = min(lo_x, min(found_roots))
        hi_x = max(hi_x, max(found_roots))

    span = max(hi_x - lo_x, 1.0)
    margin = max(span * 0.35, 0.5)
    xs = np.linspace(lo_x - margin, hi_x + margin, 700)

    ys = np.array([val if (val := _safe_eval(f, float(xi))) is not None else np.nan for xi in xs], dtype=float)
    finite_mask = np.isfinite(ys)
    has_finite = bool(np.any(finite_mask))

    if has_finite:
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name="f(x)",
                line={"color": ACCENT2, "width": 2.5},
                connectgaps=False,
                hovertemplate="x: %{x:.5f}<br>f(x): %{y:.5f}<extra>f(x)</extra>",
            )
        )

    # Reference lines: y = 0 and bracket bounds a, b
    fig.add_hline(y=0, line_color=BORDER2, line_width=1.2, line_dash="dash")
    fig.add_vline(
        x=a,
        line_color=TEXT_DIM,
        line_width=1,
        line_dash="dot",
        annotation_text="a",
        annotation_position="top left",
        annotation_font_color=TEXT_MUT,
    )
    fig.add_vline(
        x=b,
        line_color=TEXT_DIM,
        line_width=1,
        line_dash="dot",
        annotation_text="b",
        annotation_position="top right",
        annotation_font_color=TEXT_MUT,
    )

    for method, res in results.items():
        if not res["converged"] or res["root"] is None:
            continue
        root = res["root"]
        fy = _safe_eval(f, root)
        if fy is None:
            continue
        col = METHOD_COLORS[method]
        fig.add_trace(
            go.Scatter(
                x=[root],
                y=[fy],
                mode="markers",
                name=f"{method} ≈ {root:.5f}",
                marker={
                    "size": 12,
                    "color": col,
                    "line": {"color": TEXT, "width": 1.5},
                },
                hovertemplate=(
                    f"<b>{method}</b><br>"
                    "Root: %{x:.10f}<br>"
                    "f(root): %{y:.3e}<extra></extra>"
                ),
            )
        )

    layout = _base_plotly_layout("f(x) with Converged Roots", "x", "f(x)")
    if has_finite:
        finite_ys = ys[finite_mask]
        p_lo = float(np.percentile(finite_ys, 2))
        p_hi = float(np.percentile(finite_ys, 98))
        pad = max((p_hi - p_lo) * 0.3, 0.5)
        layout["yaxis"]["range"] = [p_lo - pad, p_hi + pad]

    fig.update_layout(**layout)
    return fig, has_finite


def build_execution_time_chart(results: dict[str, dict[str, Any]]) -> tuple[go.Figure, go.Figure]:
    """Build bar charts comparing execution time (ms) and iteration counts."""
    methods = [m for m, r in results.items() if r["converged"]]
    times = [results[m]["elapsed_ms"] for m in methods]
    iters = [results[m]["iters"] for m in methods]
    colors = [METHOD_COLORS[m] for m in methods]

    fig_time = go.Figure(
        data=[
            go.Bar(
                x=methods,
                y=times,
                marker_color=colors,
                text=[f"{t:.3f} ms" for t in times],
                textposition="outside",
                textfont={"color": TEXT},
                hovertemplate="<b>%{x}</b><br>Runtime: %{y:.4f} ms<extra></extra>",
            )
        ]
    )
    fig_time.update_layout(**_base_plotly_layout("Execution Time Comparison", "Method", "Time (ms)"))
    if times:
        fig_time.update_yaxes(range=[0, max(times) * 1.22 if max(times) > 0 else 1.0])

    fig_iters = go.Figure(
        data=[
            go.Bar(
                x=methods,
                y=iters,
                marker_color=colors,
                text=[str(i) for i in iters],
                textposition="outside",
                textfont={"color": TEXT},
                hovertemplate="<b>%{x}</b><br>Iterations: %{y}<extra></extra>",
            )
        ]
    )
    fig_iters.update_layout(**_base_plotly_layout("Iteration Count Comparison", "Method", "Iterations"))
    if iters:
        fig_iters.update_yaxes(range=[0, max(iters) * 1.22])

    return fig_time, fig_iters


def build_report_markdown(
    expr: str,
    params: dict[str, Any],
    results: dict[str, dict[str, Any]],
    rec: dict[str, Any],
) -> str:
    """Create a complete markdown benchmark report suitable for display and download."""
    converged = [r for r in results.values() if r["converged"]]
    min_iters = min((r["iters"] for r in converged), default=None)

    lines = [
        "# Numerical Showdown — Analysis Report",
        "",
        f"- **Function:** `f(x) = {expr}`",
        f"- **Bracket:** `[{params['a']}, {params['b']}]`",
        f"- **Initial guesses:** `x₀ = {params['x0']}`, `x₁ = {params['x1']}`",
        f"- **Tolerance:** `ε = {params['eps']:.2e}` | **α:** `{params['alpha']}` | **Max iterations:** `{params['max_iter']}`",
        "",
        "## Performance Benchmarks",
        "",
    ]

    for method, res in results.items():
        if res["converged"]:
            star = " (Fastest ★)" if min_iters is not None and res["iters"] == min_iters else ""
            lines.append(f"### {method}{star}")
            lines.append(f"- **Status:** Converged")
            lines.append(f"- **Estimated Root:** `{res['root']:.10f}`")
            lines.append(f"- **Residual |f(root)|:** `{res['residual']:.3e}`")
            lines.append(f"- **Iterations:** `{res['iters']}`")
            lines.append(f"- **Execution Time:** `{res['elapsed_ms']:.4f} ms`")
            lines.append(f"- **Final Step Error:** `{res['history'][-1]:.3e}`")
        else:
            lines.append(f"### {method}")
            lines.append(f"- **Status:** Failed")
            lines.append(f"- **Reason:** {res['reason']}")
            lines.append(f"- **Execution Time:** `{res['elapsed_ms']:.4f} ms`")
        lines.append("")

    lines.append("## Recommendation Engine")
    lines.append("")
    if rec["best"] is None:
        lines.append(f"**No method converged.** {rec['reason']}")
    else:
        lines.append(f"- **Recommended Method:** **{rec['best']}**")
        lines.append(f"- **Rationale:** {rec['reason']}")

    if rec["failed"]:
        lines.append("")
        lines.append("### Failed Methods")
        for method, res in rec["failed"].items():
            lines.append(f"- **{method}:** {res['reason']}")

    lines.extend([
        "",
        "## Method Selection Guide",
        "",
        "| Method | Order / Properties | Key Requirement |",
        "| :--- | :--- | :--- |",
        "| **Bisection** | Guaranteed linear convergence, `O(log n)` | Sign change `f(a)·f(b) < 0` on `[a, b]` |",
        "| **Newton** | Quadratic convergence near simple roots | Smooth `f(x)` and non-zero `f'(x)` |",
        "| **Secant** | Superlinear (`≈ 1.618`) without derivatives | Two distinct initial guesses `x₀ ≠ x₁` |",
        "| **Fixed-Point** | Linear convergence via `x + α·f(x)` | Contraction condition `|1 + α·f'(x*)| < 1` |",
    ])
    return "\n".join(lines)


# ══════════════════════════════════════════════════════
#  STREAMLIT UI HELPERS
# ══════════════════════════════════════════════════════

def _inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG};
            color: {TEXT};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {PANEL};
            border-right: 1px solid {BORDER};
        }}
        .ns-banner {{
            background: linear-gradient(135deg, {CARD} 0%, {CARD2} 100%);
            border: 1px solid {BORDER2};
            border-top: 3px solid {ACCENT};
            border-radius: 10px;
            padding: 18px 22px;
            margin-bottom: 18px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }}
        .ns-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {ACCENT};
            letter-spacing: 0.04em;
            margin: 0;
        }}
        .ns-subtitle {{
            font-size: 0.86rem;
            color: {TEXT_MUT};
            margin-top: 4px;
        }}
        .ns-eq-pill {{
            background-color: rgba(167, 139, 250, 0.14);
            border: 1px solid {BORDER2};
            color: {TEXT};
            padding: 8px 14px;
            border-radius: 999px;
            font-family: monospace;
            font-size: 0.92rem;
        }}
        .ns-card {{
            background-color: {CARD};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 14px 16px;
            min-height: 126px;
        }}
        .ns-card-label {{
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }}
        .ns-card-value {{
            font-size: 1.35rem;
            font-weight: 700;
            font-family: monospace;
            margin-bottom: 6px;
        }}
        .ns-card-sub {{
            font-size: 0.80rem;
            color: {TEXT_MUT};
            line-height: 1.35;
        }}
        .ns-rec-box {{
            background-color: {CARD};
            border: 1px solid {BORDER2};
            border-left: 4px solid {ACCENT2};
            border-radius: 8px;
            padding: 14px 18px;
            margin: 14px 0 18px 0;
        }}
        .ns-rec-box-warn {{
            border-left-color: {DANGER};
        }}
        .ns-badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            margin-left: 6px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    default_preset = PRESET_FUNCTIONS[0]
    defaults = {
        "preset_choice": default_preset[0],
        "expr_input": default_preset[1],
        "a_input": default_preset[2],
        "b_input": default_preset[3],
        "x0_input": default_preset[4],
        "x1_input": default_preset[5],
        "eps_input": default_preset[6],
        "alpha_input": default_preset[7],
        "max_iter_input": 100,
        "method_Bisection": True,
        "method_Newton": True,
        "method_Secant": True,
        "method_Fixed-Point": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset() -> None:
    choice = st.session_state["preset_choice"]
    preset = PRESET_MAP.get(choice)
    if not preset:
        return
    _, expr, a, b, x0, x1, eps, alpha, _ = preset
    st.session_state["expr_input"] = expr
    st.session_state["a_input"] = a
    st.session_state["b_input"] = b
    st.session_state["x0_input"] = x0
    st.session_state["x1_input"] = x1
    st.session_state["eps_input"] = eps
    st.session_state["alpha_input"] = alpha


def _render_sidebar() -> bool:
    with st.sidebar:
        st.markdown(f"<h3 style='color:{ACCENT}; margin-top:0;'>Function & Parameters</h3>", unsafe_allow_html=True)

        st.selectbox(
            "Preset Functions",
            options=[p[0] for p in PRESET_FUNCTIONS],
            key="preset_choice",
            on_change=_apply_preset,
        )
        preset = PRESET_MAP.get(st.session_state["preset_choice"])
        if preset:
            note = preset[8]
            note_col = PRESET_NOTES_COLOR.get(note, TEXT_MUT)
            st.markdown(
                f"<div style='margin:-6px 0 10px 0; font-size:0.78rem; color:{TEXT_MUT};'>"
                f"Preset expectation: <span style='color:{note_col}; font-weight:700;'>{html.escape(note)}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.text_input("Function f(x) = 0", key="expr_input", help="Python math syntax using x")
        st.caption("Allowed: `x`, `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `pi`, `e`")

        st.divider()
        st.markdown(f"<div style='color:{ACCENT2}; font-weight:700; font-size:0.85rem; margin-bottom:6px;'>INTERVAL & INITIAL GUESSES</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("Interval a", key="a_input", format="%.4f", step=0.5)
            st.number_input("Initial x₀", key="x0_input", format="%.4f", step=0.1)
        with c2:
            st.number_input("Interval b", key="b_input", format="%.4f", step=0.5)
            st.number_input("Initial x₁", key="x1_input", format="%.4f", step=0.1)

        c3, c4 = st.columns(2)
        with c3:
            st.text_input("Tolerance ε", key="eps_input")
        with c4:
            st.number_input("α (Fixed-Point)", key="alpha_input", format="%.4f", step=0.05)

        st.number_input("Max iterations", key="max_iter_input", min_value=1, max_value=5000, step=10)

        st.divider()
        st.markdown(f"<div style='color:{ACCENT3}; font-weight:700; font-size:0.85rem; margin-bottom:6px;'>ALGORITHMS</div>", unsafe_allow_html=True)
        for method in METHODS_ORDER:
            st.checkbox(method, key=f"method_{method}")

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        return st.button("▶ Run Analysis", type="primary", width="stretch")


def _render_method_cards(results: dict[str, dict[str, Any]]) -> None:
    converged = [r for r in results.values() if r["converged"]]
    min_iters = min((r["iters"] for r in converged), default=None)

    cols = st.columns(4)
    for idx, method in enumerate(METHODS_ORDER):
        col_hex = METHOD_COLORS[method]
        res = results.get(method)
        with cols[idx]:
            if res is None:
                st.markdown(
                    f"""
                    <div class="ns-card" style="border-top: 3px solid {BORDER2};">
                        <div class="ns-card-label" style="color:{TEXT_MUT};">{method}</div>
                        <div class="ns-card-value" style="color:{TEXT_DIM};">SKIPPED</div>
                        <div class="ns-card-sub">Method not selected</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif not res["converged"]:
                reason = html.escape(res["reason"])
                st.markdown(
                    f"""
                    <div class="ns-card" style="border-top: 3px solid {DANGER}; background-color: rgba(248, 113, 113, 0.06);">
                        <div class="ns-card-label" style="color:{DANGER};">{method}</div>
                        <div class="ns-card-value" style="color:{DANGER};">FAILED</div>
                        <div class="ns-card-sub" style="color:#fca5a5;">{reason}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                is_fastest = min_iters is not None and res["iters"] == min_iters
                badge = (
                    f"<span class='ns-badge' style='background:rgba(52,211,153,0.18); color:{SUCCESS};'>★ FASTEST</span>"
                    if is_fastest
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="ns-card" style="border-top: 3px solid {col_hex};">
                        <div class="ns-card-label" style="color:{col_hex};">{method}{badge}</div>
                        <div class="ns-card-value" style="color:{TEXT};">{res['root']:.6f}</div>
                        <div class="ns-card-sub">
                            {res['iters']} iters · {res['elapsed_ms']:.3f} ms<br>
                            |f(x*)| = {res['residual']:.2e}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_kpi_strip(results: dict[str, dict[str, Any]]) -> None:
    converged = [r for r in results.values() if r["converged"]]
    total_run = len(results)
    fastest_label = "—"
    best_res_label = "—"
    if converged:
        fastest = min(converged, key=lambda r: (r["iters"], r["elapsed_ms"]))
        fastest_label = f"{fastest['method']} ({fastest['iters']} iters)"
        best_res = min(converged, key=lambda r: r["residual"])
        best_res_label = f"{best_res['residual']:.2e}"
    total_ms = sum(r["elapsed_ms"] for r in results.values())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Methods Converged", f"{len(converged)} / {total_run}")
    k2.metric("Fewest Iterations", fastest_label)
    k3.metric("Lowest |f(root)|", best_res_label)
    k4.metric("Total Compute Time", f"{total_ms:.3f} ms")


def _render_comparison_table(results: dict[str, dict[str, Any]]) -> None:
    rows = []
    for method, res in results.items():
        if res["converged"]:
            rows.append(
                {
                    "Method": method,
                    "Status": "✅ Converged",
                    "Estimated Root": f"{res['root']:.10f}",
                    "|f(Root)|": f"{res['residual']:.3e}",
                    "Iterations": str(res["iters"]),
                    "Time (ms)": round(res["elapsed_ms"], 4),
                    "Final Step Error": f"{res['history'][-1]:.3e}",
                    "Notes": "Within tolerance",
                }
            )
        else:
            rows.append(
                {
                    "Method": method,
                    "Status": "❌ Failed",
                    "Estimated Root": "—",
                    "|f(Root)|": "—",
                    "Iterations": "—",
                    "Time (ms)": round(res["elapsed_ms"], 4),
                    "Final Step Error": "—",
                    "Notes": res["reason"],
                }
            )
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="The Numerical Showdown",
        page_icon="🧮",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()

    clicked = _render_sidebar()

    expr_display = html.escape(st.session_state["expr_input"].strip() or "—")
    st.markdown(
        f"""
        <div class="ns-banner">
            <div>
                <div class="ns-title">THE NUMERICAL SHOWDOWN</div>
                <div class="ns-subtitle">Root-finding algorithm benchmark suite · Streamlit + Plotly</div>
            </div>
            <div class="ns-eq-pill">f(x) = {expr_display} = 0</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_methods = [m for m in METHODS_ORDER if st.session_state.get(f"method_{m}", False)]
    valid, err_msg, params = validate_inputs(
        expr=st.session_state["expr_input"],
        a=st.session_state["a_input"],
        b=st.session_state["b_input"],
        x0=st.session_state["x0_input"],
        x1=st.session_state["x1_input"],
        eps_str=st.session_state["eps_input"],
        alpha=st.session_state["alpha_input"],
        max_iter=st.session_state["max_iter_input"],
        selected_methods=selected_methods,
    )

    if not valid:
        st.error(f"Input Validation Error: {err_msg}")
        return

    # Run on initial load or whenever button/parameters trigger a rerun with valid inputs
    _ = clicked
    results = run_benchmark(params)
    rec = generate_recommendation(params["f"], results, params["a"], params["b"])

    _render_method_cards(results)
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    _render_kpi_strip(results)

    if rec["best"] is None:
        st.markdown(
            f"""
            <div class="ns-rec-box ns-rec-box-warn">
                <strong style="color:{DANGER};">Recommendation: No Converging Method</strong><br>
                <span style="color:{TEXT};">{html.escape(rec['reason'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        best_col = METHOD_COLORS.get(rec["best"], ACCENT2)
        st.markdown(
            f"""
            <div class="ns-rec-box">
                <strong style="color:{best_col};">Recommended Algorithm → {html.escape(rec['best'])}</strong><br>
                <span style="color:{TEXT};">{html.escape(rec['reason'])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Algorithm Comparison")
    _render_comparison_table(results)

    tab_conv, tab_func, tab_perf, tab_report = st.tabs(
        ["📈 Convergence Analysis", "🎯 Function & Roots", "⚡ Execution Time", "📝 Detailed Report"]
    )

    with tab_conv:
        has_conv_data = any(r["converged"] and any(h > 0 for h in r["history"]) for r in results.values())
        if not has_conv_data:
            st.warning("No converged methods have positive step-error history to plot.")
        else:
            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(build_convergence_iter_chart(results), width="stretch")
            with c_right:
                st.plotly_chart(build_convergence_time_chart(results), width="stretch")

    with tab_func:
        fig_func, has_finite = build_function_chart(params["f"], results, params["a"], params["b"])
        if not has_finite:
            st.warning("f(x) is undefined across the displayed interval. Try adjusting [a, b].")
        st.plotly_chart(fig_func, width="stretch")

    with tab_perf:
        converged = [r for r in results.values() if r["converged"]]
        if not converged:
            st.warning("No methods converged for the current inputs, so there are no valid benchmark bars to display.")
        else:
            p_left, p_right = st.columns(2)
            fig_time, fig_iters = build_execution_time_chart(results)
            with p_left:
                st.plotly_chart(fig_time, width="stretch")
            with p_right:
                st.plotly_chart(fig_iters, width="stretch")

    with tab_report:
        report_md = build_report_markdown(params["expr"], params, results, rec)
        st.download_button(
            label="⬇ Download Report (.md)",
            data=report_md,
            file_name="numerical_showdown_report.md",
            mime="text/markdown",
        )
        st.markdown(report_md)


if __name__ == "__main__":
    main()
