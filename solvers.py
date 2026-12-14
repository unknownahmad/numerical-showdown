"""Numerical root-finding algorithms with structured convergence and error reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable

from math_utils import get_derivative, safe_evaluate

REL_ZERO_TOL = 1e-12
ABS_ZERO_FLOOR = 1e-300
DIVERGENCE_LIMIT = 1e12
STAGNATION_WINDOW = 15


@dataclass
class SolverResult:
    """Structured result returned by all root-finding algorithms."""

    root: float | None
    converged: bool
    iterations: int
    history: list[float] = field(default_factory=list)
    time_history: list[float] = field(default_factory=list)
    elapsed_ms: float = 0.0
    residual: float | None = None
    status: str = "failed"
    message: str = ""


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, (bool, complex)):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _validate_common(eps: Any, max_iter: Any) -> tuple[float | None, int | None, str | None]:
    if not _is_finite_real(eps):
        return None, None, "Tolerance ε must be a finite real number."
    eps_f = float(eps)
    if eps_f <= 0.0:
        return None, None, "Tolerance ε must be strictly positive (> 0)."

    if isinstance(max_iter, bool) or not isinstance(max_iter, int):
        return None, None, "Maximum iterations must be an integer."
    if max_iter < 1:
        return None, None, "Maximum iterations must be at least 1."

    return eps_f, max_iter, None


def _fail(
    message: str,
    t0: float,
    iterations: int = 0,
    history: list[float] | None = None,
    time_history: list[float] | None = None,
) -> SolverResult:
    return SolverResult(
        root=None,
        converged=False,
        iterations=iterations,
        history=history or [],
        time_history=time_history or [],
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        residual=None,
        status="failed",
        message=message,
    )


def _succeed(
    root: float,
    iterations: int,
    residual: float,
    message: str,
    t0: float,
    history: list[float] | None = None,
    time_history: list[float] | None = None,
) -> SolverResult:
    return SolverResult(
        root=float(root),
        converged=True,
        iterations=iterations,
        history=history or [],
        time_history=time_history or [],
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        residual=float(residual),
        status="converged",
        message=message,
    )


def _same_sign(u: float, v: float) -> bool:
    return (u > 0.0 and v > 0.0) or (u < 0.0 and v < 0.0)


def _opposite_sign(u: float, v: float) -> bool:
    return (u > 0.0 and v < 0.0) or (u < 0.0 and v > 0.0)


def _is_stagnating(history: list[float], window: int = STAGNATION_WINDOW) -> bool:
    if len(history) < window:
        return False
    recent = history[-window:]
    return all(recent[j] >= recent[j - 1] * (1.0 - 1e-12) for j in range(1, window))


def bisection(
    f: Callable[[float], Any],
    a: float,
    b: float,
    eps: float,
    max_iter: int = 100,
) -> SolverResult:
    """Find a root of f on [a, b] via the Bisection method."""
    t0 = time.perf_counter()
    eps_f, max_iters, err = _validate_common(eps, max_iter)
    if err is not None or eps_f is None or max_iters is None:
        return _fail(err or "Invalid solver parameters.", t0)

    if not _is_finite_real(a) or not _is_finite_real(b):
        return _fail("Interval endpoints a and b must be finite real numbers.", t0)
    a_f, b_f = float(a), float(b)
    if a_f >= b_f:
        return _fail("Invalid bracket: require a < b.", t0)

    fa, err_a = safe_evaluate(f, a_f)
    if fa is None:
        return _fail(f"Invalid endpoint f(a): {err_a}", t0)
    fb, err_b = safe_evaluate(f, b_f)
    if fb is None:
        return _fail(f"Invalid endpoint f(b): {err_b}", t0)

    if fa == 0.0:
        return _succeed(a_f, 0, 0.0, "Exact root found at left endpoint a.", t0)
    if fb == 0.0:
        return _succeed(b_f, 0, 0.0, "Exact root found at right endpoint b.", t0)

    if _same_sign(fa, fb):
        return _fail("No sign change on [a, b] (f(a) and f(b) have the same sign).", t0)

    if (b_f - a_f) / 2.0 <= eps_f:
        c = (a_f + b_f) / 2.0
        fc, err_c = safe_evaluate(f, c)
        if fc is None:
            return _fail(f"Midpoint evaluation failed: {err_c}", t0)
        return _succeed(
            c,
            0,
            abs(fc),
            "Interval already satisfies tolerance ε.",
            t0,
        )

    history: list[float] = []
    time_history: list[float] = []

    for i in range(1, max_iters + 1):
        c = (a_f + b_f) / 2.0
        fc, err_c = safe_evaluate(f, c)
        if fc is None:
            return _fail(
                f"Evaluation failed at midpoint step {i}: {err_c}",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        if fc == 0.0:
            history.append((b_f - a_f) / 2.0)
            time_history.append((time.perf_counter() - t0) * 1000.0)
            return _succeed(
                c,
                i,
                0.0,
                f"Exact root found at midpoint in {i} iteration(s).",
                t0,
                history=history,
                time_history=time_history,
            )

        if _opposite_sign(fa, fc):
            b_f = c
            fb = fc
        else:
            a_f = c
            fa = fc

        half_width = (b_f - a_f) / 2.0
        history.append(half_width)
        time_history.append((time.perf_counter() - t0) * 1000.0)

        if half_width <= eps_f:
            root_est = (a_f + b_f) / 2.0
            f_root, err_r = safe_evaluate(f, root_est)
            if f_root is None:
                return _fail(
                    f"Final midpoint evaluation failed: {err_r}",
                    t0,
                    iterations=i,
                    history=history,
                    time_history=time_history,
                )
            return _succeed(
                root_est,
                i,
                abs(f_root),
                f"Converged in {i} iteration(s).",
                t0,
                history=history,
                time_history=time_history,
            )

    return _fail(
        f"Did not converge within {max_iters} iterations.",
        t0,
        iterations=max_iters,
        history=history,
        time_history=time_history,
    )


def newton(
    f: Callable[[float], Any],
    x0: float,
    eps: float,
    max_iter: int = 100,
) -> SolverResult:
    """Find a root of f starting from x0 via the Newton-Raphson method."""
    t0 = time.perf_counter()
    eps_f, max_iters, err = _validate_common(eps, max_iter)
    if err is not None or eps_f is None or max_iters is None:
        return _fail(err or "Invalid solver parameters.", t0)

    if not _is_finite_real(x0):
        return _fail("Initial guess x₀ must be a finite real number.", t0)
    x = float(x0)

    fx, err_x = safe_evaluate(f, x)
    if fx is None:
        return _fail(f"Invalid starting point x₀: {err_x}", t0)

    if fx == 0.0:
        return _succeed(x, 0, 0.0, "Exact root found at initial guess x₀.", t0)

    history: list[float] = []
    time_history: list[float] = []

    for i in range(1, max_iters + 1):
        try:
            dfx = get_derivative(f, x)
        except ValueError as exc:
            return _fail(
                str(exc),
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        deriv_tol = max(REL_ZERO_TOL * abs(fx), ABS_ZERO_FLOOR)
        if abs(dfx) <= deriv_tol:
            return _fail(
                f"Near-zero derivative (|f'(x)| <= {deriv_tol:.2e}) at x = {x:.6g}.",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        x_next = x - fx / dfx
        if not math.isfinite(x_next) or abs(x_next) > DIVERGENCE_LIMIT:
            return _fail(
                f"Diverged: iterate exceeded limit at step {i}.",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        fx_next, err_next = safe_evaluate(f, x_next)
        if fx_next is None:
            return _fail(
                f"Evaluation failed at step {i}: {err_next}",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        step_error = abs(x_next - x)
        history.append(step_error)
        time_history.append((time.perf_counter() - t0) * 1000.0)

        if fx_next == 0.0 or step_error < eps_f:
            return _succeed(
                x_next,
                i,
                abs(fx_next),
                f"Converged in {i} iteration(s).",
                t0,
                history=history,
                time_history=time_history,
            )

        if _is_stagnating(history):
            return _fail(
                f"Stagnated without progress over {STAGNATION_WINDOW} iterations.",
                t0,
                iterations=i,
                history=history,
                time_history=time_history,
            )

        x, fx = x_next, fx_next

    return _fail(
        f"Did not converge within {max_iters} iterations.",
        t0,
        iterations=max_iters,
        history=history,
        time_history=time_history,
    )


def secant(
    f: Callable[[float], Any],
    x0: float,
    x1: float,
    eps: float,
    max_iter: int = 100,
) -> SolverResult:
    """Find a root of f starting from x0, x1 via the Secant method."""
    t0 = time.perf_counter()
    eps_f, max_iters, err = _validate_common(eps, max_iter)
    if err is not None or eps_f is None or max_iters is None:
        return _fail(err or "Invalid solver parameters.", t0)

    if not _is_finite_real(x0) or not _is_finite_real(x1):
        return _fail("Initial guesses x₀ and x₁ must be finite real numbers.", t0)
    x0_f, x1_f = float(x0), float(x1)
    if x0_f == x1_f:
        return _fail("Initial guesses x₀ and x₁ must be distinct.", t0)

    fx0, err_0 = safe_evaluate(f, x0_f)
    if fx0 is None:
        return _fail(f"Invalid starting point x₀: {err_0}", t0)
    fx1, err_1 = safe_evaluate(f, x1_f)
    if fx1 is None:
        return _fail(f"Invalid starting point x₁: {err_1}", t0)

    if fx0 == 0.0:
        return _succeed(x0_f, 0, 0.0, "Exact root found at initial guess x₀.", t0)
    if fx1 == 0.0:
        return _succeed(x1_f, 0, 0.0, "Exact root found at initial guess x₁.", t0)

    history: list[float] = []
    time_history: list[float] = []

    for i in range(1, max_iters + 1):
        denom = fx1 - fx0
        denom_tol = max(REL_ZERO_TOL * max(abs(fx0), abs(fx1)), ABS_ZERO_FLOOR)
        if not math.isfinite(denom) or abs(denom) <= denom_tol:
            return _fail(
                f"Near-zero secant denominator (|f(x₁) - f(x₀)| <= {denom_tol:.2e}) at step {i}.",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        x2 = x1_f - fx1 * (x1_f - x0_f) / denom
        if not math.isfinite(x2) or abs(x2) > DIVERGENCE_LIMIT:
            return _fail(
                f"Diverged: iterate exceeded limit at step {i}.",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        fx2, err_2 = safe_evaluate(f, x2)
        if fx2 is None:
            return _fail(
                f"Evaluation failed at step {i}: {err_2}",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        step_error = abs(x2 - x1_f)
        history.append(step_error)
        time_history.append((time.perf_counter() - t0) * 1000.0)

        if fx2 == 0.0 or step_error < eps_f:
            return _succeed(
                x2,
                i,
                abs(fx2),
                f"Converged in {i} iteration(s).",
                t0,
                history=history,
                time_history=time_history,
            )

        if _is_stagnating(history):
            return _fail(
                f"Stagnated without progress over {STAGNATION_WINDOW} iterations.",
                t0,
                iterations=i,
                history=history,
                time_history=time_history,
            )

        x0_f, x1_f = x1_f, x2
        fx0, fx1 = fx1, fx2

    return _fail(
        f"Did not converge within {max_iters} iterations.",
        t0,
        iterations=max_iters,
        history=history,
        time_history=time_history,
    )


def fixed_point(
    f: Callable[[float], Any],
    x0: float,
    alpha: float,
    eps: float,
    max_iter: int = 100,
) -> SolverResult:
    """Find a root of f via Fixed-Point Iteration g(x) = x + alpha * f(x)."""
    t0 = time.perf_counter()
    eps_f, max_iters, err = _validate_common(eps, max_iter)
    if err is not None or eps_f is None or max_iters is None:
        return _fail(err or "Invalid solver parameters.", t0)

    if not _is_finite_real(x0):
        return _fail("Initial guess x₀ must be a finite real number.", t0)
    if not _is_finite_real(alpha) or float(alpha) == 0.0:
        return _fail("Relaxation parameter α must be finite and non-zero.", t0)

    x = float(x0)
    alpha_f = float(alpha)

    fx, err_x = safe_evaluate(f, x)
    if fx is None:
        return _fail(f"Invalid starting point x₀: {err_x}", t0)

    if fx == 0.0:
        return _succeed(x, 0, 0.0, "Exact root found at initial guess x₀.", t0)

    history: list[float] = []
    time_history: list[float] = []

    for i in range(1, max_iters + 1):
        x_next = x + alpha_f * fx
        if not math.isfinite(x_next) or abs(x_next) > DIVERGENCE_LIMIT:
            return _fail(
                f"Diverged: iterate exceeded limit at step {i}.",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        fx_next, err_next = safe_evaluate(f, x_next)
        if fx_next is None:
            return _fail(
                f"Evaluation failed at step {i}: {err_next}",
                t0,
                iterations=len(history),
                history=history,
                time_history=time_history,
            )

        step_error = abs(x_next - x)
        history.append(step_error)
        time_history.append((time.perf_counter() - t0) * 1000.0)

        if fx_next == 0.0 or (step_error < eps_f and abs(fx_next) <= eps_f):
            return _succeed(
                x_next,
                i,
                abs(fx_next),
                f"Converged in {i} iteration(s).",
                t0,
                history=history,
                time_history=time_history,
            )

        if _is_stagnating(history):
            return _fail(
                f"Stagnated without progress over {STAGNATION_WINDOW} iterations.",
                t0,
                iterations=i,
                history=history,
                time_history=time_history,
            )

        x, fx = x_next, fx_next

    return _fail(
        f"Did not converge within {max_iters} iterations.",
        t0,
        iterations=max_iters,
        history=history,
        time_history=time_history,
    )
