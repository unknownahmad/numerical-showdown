"""Streamlit web dashboard for The Numerical Showdown."""

from __future__ import annotations

import html
import math
import statistics
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from math_utils import (
    ExpressionError,
    get_derivative,
    parse_function,
    safe_evaluate,
    validate_expression,
)
from solvers import SolverResult, bisection, fixed_point, newton, secant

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
DEFAULT_TIMING_RUNS = 7
SUB_MS_NOISE_THRESHOLD_MS = 0.1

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


# ══════════════════════════════════════════════════════
#  VALIDATION & SAFE SOLVER ENGINE
# ══════════════════════════════════════════════════════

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
    try:
        validate_expression(expr)
    except ExpressionError as exc:
        return False, str(exc), {}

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


def _result_to_dict(method: str, res: SolverResult) -> dict[str, Any]:
    """Map a SolverResult instance to the dashboard result dictionary."""
    elapsed = float(res.elapsed_ms) if _is_valid_nonneg(res.elapsed_ms) else None
    return {
        "method": method,
        "converged": bool(res.converged),
        "status": "Converged" if res.converged else "Failed",
        "reason": res.message,
        "root": float(res.root) if res.converged and res.root is not None else None,
        "residual": float(res.residual) if res.converged and res.residual is not None else None,
        "iters": int(res.iterations),
        "history": [float(h) for h in res.history],
        "t_history": [float(t) for t in res.time_history],
        "elapsed_ms": elapsed,
        "median_ms": elapsed,
        "min_ms": elapsed,
        "max_ms": elapsed,
        "timing_runs": 1 if elapsed is not None else 0,
    }


def _is_valid_nonneg(val: Any) -> bool:
    if val is None or isinstance(val, (bool, complex)):
        return False
    try:
        val_f = float(val)
        return math.isfinite(val_f) and val_f >= 0.0
    except (TypeError, ValueError):
        return False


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
    """Run one solver from solvers.py and return a normalized result dict."""
    runners: dict[str, Callable[[], SolverResult]] = {
        "Bisection": lambda: bisection(f, a, b, eps, max_iter),
        "Newton": lambda: newton(f, x0, eps, max_iter),
        "Secant": lambda: secant(f, x0, x1, eps, max_iter),
        "Fixed-Point": lambda: fixed_point(f, x0, alpha, eps, max_iter),
    }
    res = runners[method]()
    return _result_to_dict(method, res)


def run_benchmark(
    params: dict[str, Any],
    timing_runs: int = DEFAULT_TIMING_RUNS,
) -> dict[str, dict[str, Any]]:
    """Run representative convergence trace plus repeated timing runs per selected method."""
    runs = max(1, int(timing_runs))
    results: dict[str, dict[str, Any]] = {}

    for method in METHODS_ORDER:
        if method not in params["selected_methods"]:
            continue

        rep = run_method_safe(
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

        samples: list[float] = []
        if _is_valid_nonneg(rep["elapsed_ms"]):
            samples.append(float(rep["elapsed_ms"]))

        for _ in range(runs - 1):
            extra = run_method_safe(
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
            if _is_valid_nonneg(extra["elapsed_ms"]):
                samples.append(float(extra["elapsed_ms"]))

        if samples:
            median_ms = float(statistics.median(samples))
            rep["elapsed_ms"] = median_ms
            rep["median_ms"] = median_ms
            rep["min_ms"] = min(samples)
            rep["max_ms"] = max(samples)
            rep["timing_runs"] = len(samples)
        else:
            rep["elapsed_ms"] = None
            rep["median_ms"] = None
            rep["min_ms"] = None
            rep["max_ms"] = None
            rep["timing_runs"] = 0

        results[method] = rep

    return results


def summarize_benchmark(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute fair rankings and summary metrics strictly over converged methods."""
    converged = {m: r for m, r in results.items() if r.get("converged")}
    failed = {m: r for m, r in results.items() if not r.get("converged")}

    min_iters = min((int(r["iters"]) for r in converged.values()), default=None)
    fewest_iters_methods = (
        [m for m, r in converged.items() if int(r["iters"]) == min_iters]
        if min_iters is not None
        else []
    )

    timed_converged = {
        m: float(r["elapsed_ms"])
        for m, r in converged.items()
        if _is_valid_nonneg(r.get("elapsed_ms"))
    }
    min_elapsed_ms = min(timed_converged.values(), default=None)
    fastest_runtime_methods = (
        [m for m, t in timed_converged.items() if t == min_elapsed_ms]
        if min_elapsed_ms is not None
        else []
    )

    residual_converged = {
        m: float(r["residual"])
        for m, r in converged.items()
        if _is_valid_nonneg(r.get("residual"))
    }
    lowest_residual_method = (
        min(residual_converged, key=lambda m: residual_converged[m])
        if residual_converged
        else None
    )

    missing_timing_methods = [m for m in converged if m not in timed_converged]
    sub_ms_methods = [
        m for m, t in timed_converged.items() if t < SUB_MS_NOISE_THRESHOLD_MS
    ]

    warnings: list[str] = []
    if missing_timing_methods:
        warnings.append(
            f"Timing measurement unavailable for {', '.join(missing_timing_methods)}."
        )
    if sub_ms_methods:
        warnings.append(
            f"Median runtimes below {SUB_MS_NOISE_THRESHOLD_MS:.1f} ms "
            f"({', '.join(sub_ms_methods)}) are sensitive to timer jitter and OS scheduling; "
            "small runtime differences on one function do not imply universal speed superiority."
        )

    return {
        "total_run": len(results),
        "converged": converged,
        "failed": failed,
        "min_iters": min_iters,
        "fewest_iters_methods": fewest_iters_methods,
        "min_elapsed_ms": min_elapsed_ms,
        "fastest_runtime_methods": fastest_runtime_methods,
        "lowest_residual_method": lowest_residual_method,
        "missing_timing_methods": missing_timing_methods,
        "sub_ms_methods": sub_ms_methods,
        "timing_warning": " ".join(warnings),
    }


def _assess_method_conditions(
    f: Callable[[float], Any],
    a: float,
    b: float,
    x0: float | None,
    x1: float | None,
    alpha: float | None,
) -> dict[str, dict[str, Any]]:
    """Inspect input eligibility and local properties for each numerical method."""
    conditions: dict[str, dict[str, Any]] = {}

    # Bisection eligibility
    fa, err_a = safe_evaluate(f, a)
    fb, err_b = safe_evaluate(f, b)
    if a >= b:
        conditions["Bisection"] = {
            "eligible": False,
            "summary": "Invalid bracket (require a < b).",
        }
    elif fa is None or fb is None:
        conditions["Bisection"] = {
            "eligible": False,
            "summary": f"Endpoint domain error ({err_a or err_b}).",
        }
    elif fa == 0.0 or fb == 0.0:
        conditions["Bisection"] = {
            "eligible": True,
            "summary": "An endpoint is already an exact root; continuity on [a, b] is assumed.",
        }
    elif (fa > 0.0 and fb < 0.0) or (fa < 0.0 and fb > 0.0):
        conditions["Bisection"] = {
            "eligible": True,
            "summary": "Valid sign-changing bracket f(a)·f(b) < 0 (continuity on [a, b] assumed).",
        }
    else:
        conditions["Bisection"] = {
            "eligible": False,
            "summary": "No sign change at endpoints (f(a) and f(b) share the same sign).",
        }

    # Newton eligibility
    if x0 is None:
        conditions["Newton"] = {"eligible": None, "summary": "Initial guess x₀ not supplied."}
    else:
        fx0, err_x0 = safe_evaluate(f, x0)
        if fx0 is None:
            conditions["Newton"] = {"eligible": False, "summary": f"f(x₀) undefined ({err_x0})."}
        else:
            try:
                dfx0 = get_derivative(f, x0)
                if abs(dfx0) <= max(1e-12 * abs(fx0), 1e-300):
                    conditions["Newton"] = {
                        "eligible": False,
                        "summary": "Derivative f'(x₀) is near zero.",
                    }
                else:
                    conditions["Newton"] = {
                        "eligible": True,
                        "summary": f"Usable finite-difference derivative at x₀ (f'(x₀) ≈ {dfx0:.3g}).",
                    }
            except ValueError as exc:
                conditions["Newton"] = {"eligible": False, "summary": str(exc)}

    # Secant eligibility
    if x0 is None or x1 is None:
        conditions["Secant"] = {"eligible": None, "summary": "Initial guesses x₀, x₁ not supplied."}
    elif x0 == x1:
        conditions["Secant"] = {"eligible": False, "summary": "Initial guesses x₀ and x₁ must differ."}
    else:
        fx0, err_x0 = safe_evaluate(f, x0)
        fx1, err_x1 = safe_evaluate(f, x1)
        if fx0 is None or fx1 is None:
            conditions["Secant"] = {"eligible": False, "summary": f"Starting evaluation failed ({err_x0 or err_x1})."}
        elif fx1 == fx0:
            conditions["Secant"] = {"eligible": False, "summary": "Zero initial secant slope (f(x₁) = f(x₀))."}
        else:
            conditions["Secant"] = {
                "eligible": True,
                "summary": "Two distinct valid starting points without requiring explicit f'(x).",
            }

    # Fixed-Point eligibility
    if x0 is None or alpha is None:
        conditions["Fixed-Point"] = {"eligible": None, "summary": "x₀ or α not supplied."}
    elif alpha == 0.0:
        conditions["Fixed-Point"] = {"eligible": False, "summary": "Relaxation α cannot be 0."}
    else:
        fx0, err_x0 = safe_evaluate(f, x0)
        if fx0 is None:
            conditions["Fixed-Point"] = {"eligible": False, "summary": f"f(x₀) undefined ({err_x0})."}
        else:
            try:
                dfx0 = get_derivative(f, x0)
                contraction = abs(1.0 + alpha * dfx0)
                conditions["Fixed-Point"] = {
                    "eligible": contraction < 1.0,
                    "summary": (
                        f"Local |g'(x₀)| = |1 + α·f'(x₀)| ≈ {contraction:.3g} "
                        f"({'contractive' if contraction < 1.0 else 'non-contractive'} at x₀)."
                    ),
                }
            except ValueError:
                conditions["Fixed-Point"] = {
                    "eligible": None,
                    "summary": "Could not estimate local contraction factor |1 + α·f'(x₀)|.",
                }

    return conditions


def generate_recommendation(
    f: Callable[[float], Any],
    results: dict[str, dict[str, Any]],
    a: float,
    b: float,
    x0: float | None = None,
    x1: float | None = None,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Recommend a converged method using input eligibility, theoretical traits, and observed outcomes."""
    summary = summarize_benchmark(results)
    successful = summary["converged"]
    failed = summary["failed"]
    conditions = _assess_method_conditions(f, a, b, x0, x1, alpha)

    if not successful:
        failed_notes = "; ".join(f"{m}: {r['reason']}" for m, r in failed.items())
        return {
            "best": None,
            "reason": (
                "No selected method converged under the current inputs, so no winner can be recommended."
            ),
            "theoretical_notes": (
                "Each root-finding algorithm requires specific starting conditions: a continuous sign-changing "
                "bracket for Bisection, a usable non-zero derivative near the root for Newton, distinct well-placed "
                "points for Secant, and a contraction |1 + α·f'(x*)| < 1 for Fixed-Point."
            ),
            "observed_notes": failed_notes or "No methods were executed.",
            "risks": [
                "Adjust the bracket [a, b] so f(a) and f(b) have opposite signs, refine x₀/x₁ near a root, "
                "or tune α for Fixed-Point."
            ],
            "conditions": conditions,
            "failed": failed,
        }

    risks: list[str] = []
    roots = [r["root"] for r in successful.values() if r.get("root") is not None]
    if len(roots) >= 2 and (max(roots) - min(roots)) > 1e-4:
        distinct = ", ".join(f"{m}: {r['root']:.6f}" for m, r in successful.items() if r.get("root") is not None)
        risks.append(
            f"Multiple distinct roots were found across methods ({distinct}); verify which root is desired."
        )

    if len(successful) == 1:
        best = next(iter(successful))
    elif "Newton" in successful and "Secant" in successful:
        n_iters = int(successful["Newton"]["iters"])
        s_iters = int(successful["Secant"]["iters"])
        best = "Newton" if n_iters <= s_iters else "Secant"
    elif "Newton" in successful:
        best = "Newton"
    elif "Secant" in successful:
        best = "Secant"
    elif "Bisection" in successful:
        best = "Bisection"
    else:
        best = next(iter(successful))

    best_res = successful[best]
    best_time_str = (
        f"{best_res['elapsed_ms']:.4f} ms median"
        if _is_valid_nonneg(best_res.get("elapsed_ms"))
        else "runtime unavailable"
    )

    if best == "Newton":
        theoretical_notes = (
            "Newton-Raphson achieves quadratic local convergence near simple roots when f is differentiable and "
            "f'(x) remains non-zero along the iterates."
        )
        risks.append(
            "Convergence is local: poor initial guesses, inflection points, or flat derivatives (f'(x) ≈ 0) can cause divergence; "
            "this implementation also approximates f'(x) via finite differences."
        )
    elif best == "Secant":
        theoretical_notes = (
            "Secant achieves superlinear local convergence (order ≈ 1.618) without requiring derivative evaluation."
        )
        risks.append(
            "Convergence is not globally guaranteed and depends on x₀, x₁; near-equal iterates f(x₁) ≈ f(x₀) stall the denominator."
        )
    elif best == "Bisection":
        theoretical_notes = (
            "Bisection exhibits reliable linear convergence (error halves every iteration) whenever f is continuous on [a, b] "
            "and f(a)·f(b) < 0 (or an endpoint is a root)."
        )
        risks.append(
            "Slower linear convergence than Newton or Secant, and continuity on [a, b] is assumed rather than verified across the entire interval."
        )
    else:
        theoretical_notes = (
            "Fixed-Point Iteration g(x) = x + α·f(x) converges linearly only when the local contraction condition "
            "|1 + α·f'(x*)| < 1 holds in a neighborhood of the root."
        )
        risks.append(
            "Highly sensitive to α and initial guess x₀; small changes in α or slope can cause slow convergence, oscillation, or divergence."
        )

    obs_parts = [
        f"{best} converged in {best_res['iters']} iteration(s) ({best_time_str}, residual |f(x*)| = {best_res['residual']:.2e})."
    ]
    if "Bisection" in successful and best != "Bisection":
        b_res = successful["Bisection"]
        obs_parts.append(
            f"Bisection also converged reliably on the bracket in {b_res['iters']} iteration(s) and remains a safer bracketed fallback."
        )
    if summary["fewest_iters_methods"] and best not in summary["fewest_iters_methods"]:
        fewest_m = summary["fewest_iters_methods"][0]
        obs_parts.append(
            f"{fewest_m} used fewer iterations ({summary['min_iters']})."
        )
    if summary["fastest_runtime_methods"] and best not in summary["fastest_runtime_methods"]:
        fastest_m = summary["fastest_runtime_methods"][0]
        obs_parts.append(
            f"{fastest_m} recorded a lower median runtime ({summary['min_elapsed_ms']:.4f} ms)."
        )
    if failed:
        obs_parts.append(f"Excluded failed method(s): {', '.join(failed.keys())}.")

    observed_notes = " ".join(obs_parts)
    if len(successful) == 1:
        reason = f"{best} was the only selected method that converged. {observed_notes}"
    else:
        reason = f"{observed_notes} {theoretical_notes}"

    return {
        "best": best,
        "reason": reason,
        "theoretical_notes": theoretical_notes,
        "observed_notes": observed_notes,
        "risks": risks,
        "conditions": conditions,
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
        points = [
            (idx, h)
            for idx, h in enumerate(res["history"], start=1)
            if math.isfinite(h) and h > 0.0
        ]
        if not points:
            continue
        iters = [p[0] for p in points]
        safe = [p[1] for p in points]
        log_err = np.log10(safe)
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
        points = [
            (t, h)
            for h, t in zip(res["history"], res["t_history"])
            if _is_valid_nonneg(t) and isinstance(h, (int, float)) and math.isfinite(h) and h > 0.0
        ]
        if not points:
            continue
        times = [p[0] for p in points]
        safe = [p[1] for p in points]
        log_err = np.log10(safe)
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

    ys = np.array(
        [val if (val := safe_evaluate(f, float(xi))[0]) is not None else np.nan for xi in xs],
        dtype=float,
    )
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
        fy, _ = safe_evaluate(f, root)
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
    """Build bar charts comparing median execution time (ms) and iteration counts for converged methods."""
    timed_methods = [
        m for m, r in results.items() if r.get("converged") and _is_valid_nonneg(r.get("elapsed_ms"))
    ]
    times = [float(results[m]["elapsed_ms"]) for m in timed_methods]
    time_colors = [METHOD_COLORS[m] for m in timed_methods]

    fig_time = go.Figure(
        data=[
            go.Bar(
                x=timed_methods,
                y=times,
                marker_color=time_colors,
                text=[f"{t:.3f} ms" for t in times],
                textposition="outside",
                textfont={"color": TEXT},
                hovertemplate="<b>%{x}</b><br>Median runtime: %{y:.4f} ms<extra></extra>",
            )
        ]
    )
    fig_time.update_layout(
        **_base_plotly_layout("Median Execution Time (Converged)", "Method", "Median Time (ms)")
    )
    if times:
        fig_time.update_yaxes(range=[0, max(times) * 1.22 if max(times) > 0 else 1.0])

    iter_methods = [m for m, r in results.items() if r.get("converged")]
    iters = [int(results[m]["iters"]) for m in iter_methods]
    iter_colors = [METHOD_COLORS[m] for m in iter_methods]

    fig_iters = go.Figure(
        data=[
            go.Bar(
                x=iter_methods,
                y=iters,
                marker_color=iter_colors,
                text=[str(i) for i in iters],
                textposition="outside",
                textfont={"color": TEXT},
                hovertemplate="<b>%{x}</b><br>Iterations: %{y}<extra></extra>",
            )
        ]
    )
    fig_iters.update_layout(
        **_base_plotly_layout("Iteration Count (Converged)", "Method", "Iterations")
    )
    if iters:
        fig_iters.update_yaxes(range=[0, max(iters) * 1.22 if max(iters) > 0 else 1.0])

    return fig_time, fig_iters


def build_report_markdown(
    expr: str,
    params: dict[str, Any],
    results: dict[str, dict[str, Any]],
    rec: dict[str, Any],
    summary: dict[str, Any] | None = None,
) -> str:
    """Create a complete markdown benchmark report consistent with the dashboard."""
    summary = summary or summarize_benchmark(results)
    converged = summary["converged"]
    failed = summary["failed"]
    min_iters = summary["min_iters"]

    lines = [
        "# Numerical Showdown — Analysis Report",
        "",
        "## 1. Function and Input Parameters",
        "",
        f"- **Function:** `f(x) = {expr}`",
        f"- **Bracket:** `[{params['a']}, {params['b']}]`",
        f"- **Initial guesses:** `x₀ = {params['x0']}`, `x₁ = {params['x1']}`",
        f"- **Tolerance:** `ε = {params['eps']:.2e}` | **α:** `{params['alpha']}` | **Max iterations:** `{params['max_iter']}`",
        "",
        "## 2. Methods Attempted",
        "",
        ", ".join(results.keys()) if results else "None",
        "",
        "## 3. Results and Convergence Status",
        "",
        "| Method | Status | Iterations | Median Time (ms) | Notes |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]

    for method, res in results.items():
        status_label = "Converged" if res["converged"] else "Failed"
        iters_str = str(res["iters"]) if (res["converged"] or res["iters"] > 0) else "—"
        time_str = f"{float(res['elapsed_ms']):.4f}" if _is_valid_nonneg(res.get("elapsed_ms")) else "—"
        note_str = res["reason"] or "Within tolerance"
        lines.append(f"| **{method}** | {status_label} | {iters_str} | {time_str} | {note_str} |")

    lines.extend(["", "## 4. Successful Methods — Root Estimates & Residuals", ""])
    if not converged:
        lines.append("No method converged under the current parameters.")
    else:
        for method, res in converged.items():
            star = " (Fewest Iters ★)" if min_iters is not None and res["iters"] == min_iters else ""
            final_err = f"{res['history'][-1]:.3e}" if res["history"] else "— (0 iters)"
            time_str = (
                f"{float(res['elapsed_ms']):.4f} ms (median of {res.get('timing_runs', 1)} run(s))"
                if _is_valid_nonneg(res.get("elapsed_ms"))
                else "unavailable"
            )
            lines.append(f"### {method}{star}")
            lines.append(f"- **Estimated Root:** `{res['root']:.10f}`")
            lines.append(f"- **Residual |f(root)|:** `{res['residual']:.3e}`")
            lines.append(f"- **Iterations:** `{res['iters']}`")
            lines.append(f"- **Median Execution Time:** `{time_str}`")
            lines.append(f"- **Final Step Error:** `{final_err}`")
            lines.append(f"- **Details:** {res['reason']}")
            lines.append("")

    lines.extend(["## 5. Failed Methods — Explanations", ""])
    if not failed:
        lines.append("None — all attempted methods converged.")
    else:
        for method, res in failed.items():
            time_str = (
                f"{float(res['elapsed_ms']):.4f} ms"
                if _is_valid_nonneg(res.get("elapsed_ms"))
                else "unavailable"
            )
            lines.append(
                f"- **{method}:** Failed after `{res['iters']}` iteration(s) "
                f"(median time `{time_str}`) — {res['reason']}"
            )

    lines.extend(["", "## 6. Runtime and Iteration Comparison", ""])
    if not converged:
        lines.append("Only converged methods are ranked; no converged methods are available to compare.")
    else:
        fewest_str = ", ".join(summary["fewest_iters_methods"])
        lines.append(f"- **Converged Count:** `{len(converged)} / {summary['total_run']}`")
        lines.append(f"- **Fewest Iterations:** `{fewest_str}` (`{summary['min_iters']}` iteration(s))")
        if summary["fastest_runtime_methods"]:
            fastest_str = ", ".join(summary["fastest_runtime_methods"])
            lines.append(
                f"- **Fastest Median Runtime:** `{fastest_str}` (`{summary['min_elapsed_ms']:.4f} ms`)"
            )
        else:
            lines.append("- **Fastest Median Runtime:** unavailable (missing runtime measurements)")
        if summary["lowest_residual_method"]:
            lr_m = summary["lowest_residual_method"]
            lines.append(f"- **Lowest Residual |f(root)|:** `{lr_m}` (`{converged[lr_m]['residual']:.3e}`)")
        if summary["timing_warning"]:
            lines.append(f"- **Timing Caveat:** {summary['timing_warning']}")

    lines.extend(["", "## 7. Recommended Method and Explanation", ""])
    if rec["best"] is None:
        lines.append(f"**Recommended Method:** None — {rec['reason']}")
    else:
        lines.append(f"- **Recommended Method:** **{rec['best']}**")
        lines.append(f"- **Observed Outcome:** {rec['observed_notes']}")
        lines.append(f"- **Theoretical Suitability:** {rec['theoretical_notes']}")

    if rec.get("conditions"):
        lines.append("- **Input Eligibility Assessment:**")
        for m, cond in rec["conditions"].items():
            lines.append(f"  - **{m}:** {cond['summary']}")

    lines.extend(["", "## 8. Important Numerical Limitations", ""])
    for risk in rec.get("risks", []):
        lines.append(f"- {risk}")

    lines.extend([
        "",
        "| Method | Order / Properties | Key Requirement |",
        "| :--- | :--- | :--- |",
        "| **Bisection** | Linear convergence, `O(log n)` | Continuous on `[a, b]` and sign change `f(a)·f(b) < 0` (or root at endpoint) |",
        "| **Newton** | Quadratic local convergence near simple roots | Differentiable `f(x)` and non-zero `f'(x)` |",
        "| **Secant** | Superlinear local convergence (`≈ 1.618`) | Two distinct guesses `x₀ ≠ x₁` and `f(x₁) ≠ f(x₀)` |",
        "| **Fixed-Point** | Linear convergence via `x + α·f(x)` | Local contraction `|1 + α·f'(x*)| < 1` |",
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


def _render_method_cards(
    results: dict[str, dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    min_iters = summary["min_iters"]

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
                is_fewest = min_iters is not None and res["iters"] == min_iters
                badge = (
                    f"<span class='ns-badge' style='background:rgba(52,211,153,0.18); color:{SUCCESS};'>★ FEWEST ITERS</span>"
                    if is_fewest
                    else ""
                )
                time_txt = (
                    f"{float(res['elapsed_ms']):.3f} ms"
                    if _is_valid_nonneg(res.get("elapsed_ms"))
                    else "timing N/A"
                )
                st.markdown(
                    f"""
                    <div class="ns-card" style="border-top: 3px solid {col_hex};">
                        <div class="ns-card-label" style="color:{col_hex};">{method}{badge}</div>
                        <div class="ns-card-value" style="color:{TEXT};">{res['root']:.6f}</div>
                        <div class="ns-card-sub">
                            {res['iters']} iters · {time_txt}<br>
                            |f(x*)| = {res['residual']:.2e}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_kpi_strip(summary: dict[str, Any]) -> None:
    converged = summary["converged"]
    total_run = summary["total_run"]

    fewest_label = "—"
    if summary["fewest_iters_methods"]:
        fewest_str = ", ".join(summary["fewest_iters_methods"])
        fewest_label = f"{fewest_str} ({summary['min_iters']} iters)"

    fastest_label = "—"
    if summary["fastest_runtime_methods"]:
        fastest_str = ", ".join(summary["fastest_runtime_methods"])
        fastest_label = f"{fastest_str} ({summary['min_elapsed_ms']:.3f} ms)"

    best_res_label = "—"
    if summary["lowest_residual_method"]:
        lr_m = summary["lowest_residual_method"]
        best_res_label = f"{converged[lr_m]['residual']:.2e}"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Methods Converged", f"{len(converged)} / {total_run}")
    k2.metric("Fewest Iterations", fewest_label)
    k3.metric("Fastest Median Runtime", fastest_label)
    k4.metric("Lowest |f(root)|", best_res_label)

    if summary["timing_warning"]:
        st.caption(f"⏱️ {summary['timing_warning']}")


def _render_comparison_table(results: dict[str, dict[str, Any]]) -> None:
    rows = []
    for method, res in results.items():
        time_str = f"{float(res['elapsed_ms']):.4f}" if _is_valid_nonneg(res.get("elapsed_ms")) else "—"
        if res["converged"]:
            final_err = f"{res['history'][-1]:.3e}" if res["history"] else "— (0 iters)"
            rows.append(
                {
                    "Method": method,
                    "Status": "✅ Converged",
                    "Estimated Root": f"{res['root']:.10f}",
                    "|f(Root)|": f"{res['residual']:.3e}",
                    "Iterations": str(res["iters"]),
                    "Median Time (ms)": time_str,
                    "Final Step Error": final_err,
                    "Notes": res["reason"] or "Within tolerance",
                }
            )
        else:
            rows.append(
                {
                    "Method": method,
                    "Status": "❌ Failed",
                    "Estimated Root": "—",
                    "|f(Root)|": "—",
                    "Iterations": str(res["iters"]) if res["iters"] > 0 else "—",
                    "Median Time (ms)": time_str,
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
    summary = summarize_benchmark(results)
    rec = generate_recommendation(
        params["f"],
        results,
        params["a"],
        params["b"],
        x0=params["x0"],
        x1=params["x1"],
        alpha=params["alpha"],
    )

    _render_method_cards(results, summary)
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    _render_kpi_strip(summary)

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
        risk_text = html.escape(rec["risks"][0]) if rec.get("risks") else ""
        risk_line = (
            f"<br><span style='color:{TEXT_MUT}; font-size:0.86rem;'>Caveat: {risk_text}</span>"
            if risk_text
            else ""
        )
        st.markdown(
            f"""
            <div class="ns-rec-box">
                <strong style="color:{best_col};">Recommended Algorithm → {html.escape(rec['best'])}</strong><br>
                <span style="color:{TEXT};">{html.escape(rec['reason'])}</span>{risk_line}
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
        has_conv_data = any(
            r["converged"] and any(math.isfinite(h) and h > 0.0 for h in r["history"])
            for r in results.values()
        )
        if not has_conv_data:
            st.warning("No converged methods have positive step-error history to plot.")
        else:
            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(build_convergence_iter_chart(results), width="stretch")
            with c_right:
                st.plotly_chart(build_convergence_time_chart(results), width="stretch")
        if summary["failed"]:
            st.caption(f"Excluded failed method(s) from convergence curves: {', '.join(summary['failed'].keys())}.")

    with tab_func:
        fig_func, has_finite = build_function_chart(params["f"], results, params["a"], params["b"])
        if not has_finite:
            st.warning("f(x) is undefined across the displayed interval. Try adjusting [a, b].")
        st.plotly_chart(fig_func, width="stretch")
        if summary["failed"]:
            st.caption(f"Only converged root estimates are plotted; failed method(s): {', '.join(summary['failed'].keys())}.")

    with tab_perf:
        converged = summary["converged"]
        if not converged:
            st.warning("No methods converged for the current inputs, so there are no valid benchmark bars to display.")
        else:
            p_left, p_right = st.columns(2)
            fig_time, fig_iters = build_execution_time_chart(results)
            with p_left:
                st.plotly_chart(fig_time, width="stretch")
            with p_right:
                st.plotly_chart(fig_iters, width="stretch")
            if summary["failed"]:
                st.caption(f"Excluded failed method(s) from converged benchmark rankings: {', '.join(summary['failed'].keys())}.")

    with tab_report:
        report_md = build_report_markdown(params["expr"], params, results, rec, summary=summary)
        st.download_button(
            label="⬇ Download Report (.md)",
            data=report_md,
            file_name="numerical_showdown_report.md",
            mime="text/markdown",
        )
        st.markdown(report_md)


if __name__ == "__main__":
    main()
