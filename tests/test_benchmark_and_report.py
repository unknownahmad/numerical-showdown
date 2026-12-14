"""Tests for benchmarking, recommendation, report generation, and Plotly chart helpers in app.py."""

import math
import pytest

import app
from math_utils import parse_function


def _make_result(
    method: str,
    converged: bool,
    root: float | None = 1.5,
    residual: float | None = 1e-9,
    iters: int = 5,
    history: list[float] | None = None,
    t_history: list[float] | None = None,
    elapsed_ms: float | None = 0.25,
    reason: str = "",
) -> dict:
    return {
        "method": method,
        "converged": converged,
        "status": "Converged" if converged else "Failed",
        "reason": reason or ("Converged." if converged else "Failed."),
        "root": root if converged else None,
        "residual": residual if converged else None,
        "iters": iters,
        "history": history if history is not None else ([0.5, 0.1, 1e-4] if converged else []),
        "t_history": t_history if t_history is not None else ([0.05, 0.12, 0.20] if converged else []),
        "elapsed_ms": elapsed_ms,
        "median_ms": elapsed_ms,
        "min_ms": elapsed_ms,
        "max_ms": elapsed_ms,
        "timing_runs": 1 if elapsed_ms is not None else 0,
    }


class TestBenchmarkSummaryAndRepeatedRuns:
    def test_failed_methods_excluded_from_rankings(self):
        results = {
            "Bisection": _make_result("Bisection", converged=False, iters=0, elapsed_ms=0.01, reason="No sign change."),
            "Newton": _make_result("Newton", converged=True, iters=6, residual=1e-10, elapsed_ms=0.40),
            "Secant": _make_result("Secant", converged=True, iters=5, residual=2e-9, elapsed_ms=0.30),
            "Fixed-Point": _make_result("Fixed-Point", converged=False, iters=100, elapsed_ms=0.02, reason="Diverged."),
        }

        summary = app.summarize_benchmark(results)
        assert set(summary["converged"].keys()) == {"Newton", "Secant"}
        assert set(summary["failed"].keys()) == {"Bisection", "Fixed-Point"}
        assert summary["min_iters"] == 5
        assert summary["fewest_iters_methods"] == ["Secant"]
        assert summary["min_elapsed_ms"] == pytest.approx(0.30)
        assert summary["fastest_runtime_methods"] == ["Secant"]
        assert summary["lowest_residual_method"] == "Newton"

    def test_missing_and_sub_ms_runtime_measurements(self):
        results = {
            "Newton": _make_result("Newton", converged=True, iters=4, elapsed_ms=None),
            "Secant": _make_result("Secant", converged=True, iters=5, elapsed_ms=0.02),
            "Bisection": _make_result("Bisection", converged=True, iters=18, elapsed_ms=math.nan),
        }

        summary = app.summarize_benchmark(results)
        assert summary["fastest_runtime_methods"] == ["Secant"]
        assert summary["min_elapsed_ms"] == pytest.approx(0.02)
        assert set(summary["missing_timing_methods"]) == {"Newton", "Bisection"}
        assert summary["sub_ms_methods"] == ["Secant"]
        assert "Timing measurement unavailable" in summary["timing_warning"]
        assert "timer jitter" in summary["timing_warning"]

    def test_no_converged_methods_summary(self):
        results = {
            "Bisection": _make_result("Bisection", converged=False, iters=0, elapsed_ms=0.01),
            "Newton": _make_result("Newton", converged=False, iters=10, elapsed_ms=0.05),
        }
        summary = app.summarize_benchmark(results)
        assert summary["converged"] == {}
        assert summary["min_iters"] is None
        assert summary["fewest_iters_methods"] == []
        assert summary["fastest_runtime_methods"] == []
        assert summary["lowest_residual_method"] is None

    def test_repeated_benchmark_consistency_and_separate_history(self):
        ok, msg, params = app.validate_inputs(
            "x**3 - x - 2", -2.0, 2.0, 1.0, 1.5, "1e-6", -0.2, 100, app.METHODS_ORDER
        )
        assert ok, msg

        results = app.run_benchmark(params, timing_runs=5)
        assert set(results.keys()) == set(app.METHODS_ORDER)
        for method, res in results.items():
            assert res["converged"] is True
            assert res["timing_runs"] == 5
            assert res["min_ms"] <= res["median_ms"] <= res["max_ms"]
            assert res["elapsed_ms"] == pytest.approx(res["median_ms"])
            assert len(res["history"]) == res["iters"]
            assert len(res["t_history"]) == res["iters"]


class TestRecommendationEngine:
    def test_never_recommends_failed_method(self):
        f = parse_function("log(x) - 1")
        results = {
            "Bisection": _make_result("Bisection", converged=False, reason="Domain error at a=-1."),
            "Newton": _make_result("Newton", converged=False, reason="Simulated failure."),
            "Secant": _make_result("Secant", converged=False, reason="Simulated failure."),
            "Fixed-Point": _make_result("Fixed-Point", converged=True, root=math.e, residual=1e-7, iters=12),
        }
        rec = app.generate_recommendation(f, results, -1.0, 4.0, x0=2.5, x1=3.0, alpha=0.3)
        assert rec["best"] == "Fixed-Point"
        assert rec["best"] not in rec["failed"]
        assert "only selected method that converged" in rec["reason"].lower()
        assert len(rec["risks"]) >= 1

    def test_no_successful_methods_returns_none(self):
        f = parse_function("x**2 + 1")
        results = {
            "Bisection": _make_result("Bisection", converged=False, reason="No sign change."),
            "Newton": _make_result("Newton", converged=False, reason="Zero derivative."),
        }
        rec = app.generate_recommendation(f, results, -1.0, 1.0, x0=0.0, x1=0.5, alpha=-0.2)
        assert rec["best"] is None
        assert "no selected method converged" in rec["reason"].lower()

    def test_multiple_successful_methods_and_multi_root_warning(self):
        f = parse_function("exp(x) - 3*x")
        ok, _, params = app.validate_inputs(
            "exp(x) - 3*x", 0.0, 2.0, 1.0, 1.5, "1e-6", 0.5, 100, app.METHODS_ORDER
        )
        assert ok
        results = app.run_benchmark(params, timing_runs=3)
        rec = app.generate_recommendation(
            f, results, params["a"], params["b"], x0=params["x0"], x1=params["x1"], alpha=params["alpha"]
        )
        assert rec["best"] in ("Newton", "Secant")
        assert rec["best"] not in rec["failed"]
        assert "Bisection" in rec["failed"]
        assert "distinct roots" in " ".join(rec["risks"]).lower()
        assert rec["theoretical_notes"]
        assert rec["observed_notes"]


class TestReportAndChartSafety:
    def test_report_contains_all_required_sections_and_accurate_statuses(self):
        ok, _, params = app.validate_inputs(
            "log(x) - 1", -1.0, 4.0, 2.5, 3.0, "1e-6", 0.3, 100, app.METHODS_ORDER
        )
        assert ok
        results = app.run_benchmark(params, timing_runs=3)
        # Simulate one missing timing measurement to verify report handles None cleanly
        results["Newton"]["elapsed_ms"] = None
        results["Newton"]["median_ms"] = None
        summary = app.summarize_benchmark(results)
        rec = app.generate_recommendation(
            params["f"], results, params["a"], params["b"], x0=params["x0"], x1=params["x1"], alpha=params["alpha"]
        )

        report = app.build_report_markdown("log(x) - 1", params, results, rec, summary=summary)
        for heading in (
            "## 1. Function and Input Parameters",
            "## 2. Methods Attempted",
            "## 3. Results and Convergence Status",
            "## 4. Successful Methods — Root Estimates & Residuals",
            "## 5. Failed Methods — Explanations",
            "## 6. Runtime and Iteration Comparison",
            "## 7. Recommended Method and Explanation",
            "## 8. Important Numerical Limitations",
        ):
            assert heading in report

        assert "| **Bisection** | Failed |" in report
        assert "| **Newton** | Converged |" in report
        assert "unavailable" in report

    def test_charts_handle_empty_zero_error_failed_and_missing_runtimes(self):
        results = {
            "Bisection": _make_result("Bisection", converged=True, root=2.0, residual=0.0, iters=0, history=[], t_history=[], elapsed_ms=0.01),
            "Newton": _make_result("Newton", converged=True, root=2.0, residual=0.0, iters=2, history=[0.5, 0.0], t_history=[0.02, 0.04], elapsed_ms=None),
            "Secant": _make_result("Secant", converged=False, iters=5, history=[0.2, 0.3], t_history=[0.01, 0.02], elapsed_ms=0.05),
        }

        fig_iter = app.build_convergence_iter_chart(results)
        fig_time = app.build_convergence_time_chart(results)
        # Only Newton has finite positive step errors (just [0.5])
        assert len(fig_iter.data) == 1
        assert fig_iter.data[0].name == "Newton"
        assert list(fig_iter.data[0].x) == [1]
        assert len(fig_time.data) == 1
        assert list(fig_time.data[0].x) == [0.02]

        fig_tbar, fig_ibar = app.build_execution_time_chart(results)
        # Time bar excludes failed Secant and Newton (elapsed_ms=None); Iter bar excludes failed Secant
        assert list(fig_tbar.data[0].x) == ["Bisection"]
        assert list(fig_ibar.data[0].x) == ["Bisection", "Newton"]

        # All-failed case yields empty figures without crashing
        failed_only = {"Bisection": _make_result("Bisection", converged=False)}
        assert len(app.build_convergence_iter_chart(failed_only).data) == 0
        assert len(app.build_convergence_time_chart(failed_only).data) == 0
        ft_empty, fi_empty = app.build_execution_time_chart(failed_only)
        assert list(ft_empty.data[0].x) == []
        assert list(fi_empty.data[0].x) == []
