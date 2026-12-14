"""Tests for root-finding algorithms in solvers.py."""

import math
import pytest

from math_utils import parse_function
from solvers import SolverResult, bisection, fixed_point, newton, secant


class TestNormalCases:
    def test_sqrt_two(self):
        f = parse_function("x**2 - 2")
        expected = math.sqrt(2.0)
        eps = 1e-6

        results = [
            bisection(f, 1.0, 2.0, eps, max_iter=100),
            newton(f, 1.5, eps, max_iter=100),
            secant(f, 1.0, 2.0, eps, max_iter=100),
            fixed_point(f, 1.5, -0.3, eps, max_iter=100),
        ]

        for res in results:
            assert isinstance(res, SolverResult)
            assert res.converged is True
            assert res.status == "converged"
            assert res.root is not None
            assert math.isclose(res.root, expected, abs_tol=1e-5)
            assert res.residual is not None and res.residual < 1e-4
            assert res.iterations > 0
            assert len(res.history) == res.iterations
            assert len(res.time_history) == res.iterations
            assert res.elapsed_ms >= 0.0

    def test_cubic_polynomial(self):
        f = parse_function("x**3 - x - 2")
        expected = 1.5213797068045676
        eps = 1e-6

        results = [
            bisection(f, -2.0, 2.0, eps, max_iter=100),
            newton(f, 1.0, eps, max_iter=100),
            secant(f, 1.0, 1.5, eps, max_iter=100),
            fixed_point(f, 1.0, -0.2, eps, max_iter=100),
        ]

        for res in results:
            assert res.converged is True
            assert res.root is not None
            assert math.isclose(res.root, expected, abs_tol=1e-5)
            assert res.iterations > 0

    def test_cos_minus_x(self):
        f = parse_function("cos(x) - x")
        expected = 0.7390851332151607
        eps = 1e-6

        results = [
            bisection(f, 0.0, 2.0, eps, max_iter=100),
            newton(f, 0.7, eps, max_iter=100),
            secant(f, 0.7, 1.0, eps, max_iter=100),
            fixed_point(f, 0.7, 0.5, eps, max_iter=100),
        ]

        for res in results:
            assert res.converged is True
            assert res.root is not None
            assert math.isclose(res.root, expected, abs_tol=1e-5)
            assert res.iterations > 0


class TestBisectionEdgeCases:
    def test_exact_root_at_left_endpoint(self):
        f = parse_function("x**2 - 4")
        res = bisection(f, 2.0, 5.0, 1e-6)
        assert res.converged is True
        assert res.root == 2.0
        assert res.residual == 0.0
        assert res.iterations == 0

    def test_exact_root_at_right_endpoint(self):
        f = parse_function("x**2 - 4")
        res = bisection(f, 0.0, 2.0, 1e-6)
        assert res.converged is True
        assert res.root == 2.0
        assert res.residual == 0.0
        assert res.iterations == 0

    def test_interval_already_within_tolerance(self):
        f = parse_function("x - 1.5")
        res = bisection(f, 1.4999, 1.5001, 1e-2)
        assert res.converged is True
        assert res.root is not None
        assert math.isclose(res.root, 1.5, abs_tol=1e-6)
        assert res.iterations == 0
        assert res.history == []

    def test_no_sign_change_fails(self):
        f = parse_function("x**2 + 1")
        res = bisection(f, -2.0, 2.0, 1e-6)
        assert res.converged is False
        assert res.status == "failed"
        assert res.root is None
        assert res.residual is None

    def test_invalid_interval_order_fails(self):
        f = parse_function("x")
        res = bisection(f, 2.0, 1.0, 1e-6)
        assert res.converged is False
        assert res.root is None

    def test_non_finite_endpoint_fails(self):
        f = parse_function("log(x) - 1")
        res = bisection(f, -1.0, 4.0, 1e-6)
        assert res.converged is False
        assert res.root is None
        assert "f(a)" in res.message or "Domain" in res.message


class TestNewtonEdgeCases:
    def test_zero_derivative_fails(self):
        f = parse_function("x**2 + 1")
        res = newton(f, 0.0, 1e-6)
        assert res.converged is False
        assert res.status == "failed"
        assert res.root is None
        assert "derivative" in res.message.lower()

    def test_domain_error_at_start_fails(self):
        f = parse_function("1 / x - 1")
        res = newton(f, 0.0, 1e-6)
        assert res.converged is False
        assert res.root is None


class TestSecantEdgeCases:
    def test_zero_denominator_fails(self):
        f = parse_function("x**2 + 1")
        res = secant(f, -1.0, 1.0, 1e-6)
        assert res.converged is False
        assert res.status == "failed"
        assert res.root is None
        assert "denominator" in res.message.lower()

    def test_equal_initial_guesses_fail(self):
        f = parse_function("x**2 - 2")
        res = secant(f, 1.0, 1.0, 1e-6)
        assert res.converged is False
        assert res.root is None


class TestFixedPointEdgeCases:
    def test_divergence_fails(self):
        f = parse_function("x**2 - 2*x - 3")
        res = fixed_point(f, -0.5, 0.8, 1e-6, max_iter=100)
        assert res.converged is False
        assert res.status == "failed"
        assert res.root is None

    def test_oscillating_non_convergence_fails(self):
        f = parse_function("cos(x) - x")
        res = fixed_point(f, 0.7, -0.5, 1e-6, max_iter=100)
        assert res.converged is False
        assert res.root is None

    def test_stagnating_two_cycle_fails(self):
        f = parse_function("-2 * x")
        res = fixed_point(f, 1.0, 1.0, 1e-6, max_iter=100)
        assert res.converged is False
        assert res.root is None
        assert "stagnated" in res.message.lower()

    def test_zero_alpha_fails(self):
        f = parse_function("x - 1")
        res = fixed_point(f, 0.0, 0.0, 1e-6)
        assert res.converged is False
        assert res.root is None


class TestMaxIterationsAndParameterValidation:
    def test_max_iterations_reached_all_solvers(self):
        f = parse_function("x**3 - x - 2")
        eps = 1e-12
        max_iter = 2

        results = [
            bisection(f, 1.0, 2.0, eps, max_iter=max_iter),
            newton(f, 1.0, eps, max_iter=max_iter),
            secant(f, 1.0, 1.5, eps, max_iter=max_iter),
            fixed_point(f, 1.0, -0.2, eps, max_iter=max_iter),
        ]

        for res in results:
            assert res.converged is False
            assert res.status == "failed"
            assert res.root is None
            assert res.iterations == max_iter
            assert "within 2 iterations" in res.message

    @pytest.mark.parametrize("bad_eps", [0.0, -1e-6, math.nan, math.inf])
    def test_invalid_tolerance_fails(self, bad_eps):
        f = parse_function("x - 1")
        assert bisection(f, 0.0, 2.0, bad_eps).converged is False
        assert newton(f, 0.0, bad_eps).converged is False
        assert secant(f, 0.0, 2.0, bad_eps).converged is False
        assert fixed_point(f, 0.0, -0.5, bad_eps).converged is False

    @pytest.mark.parametrize("bad_max_iter", [0, -5, 2.5, True])
    def test_invalid_max_iter_fails(self, bad_max_iter):
        f = parse_function("x - 1")
        assert bisection(f, 0.0, 2.0, 1e-6, bad_max_iter).converged is False
        assert newton(f, 0.0, 1e-6, bad_max_iter).converged is False
        assert secant(f, 0.0, 2.0, 1e-6, bad_max_iter).converged is False
        assert fixed_point(f, 0.0, -0.5, 1e-6, bad_max_iter).converged is False

    @pytest.mark.parametrize("bad_guess", [math.nan, math.inf, -math.inf])
    def test_non_finite_initial_guesses_fail(self, bad_guess):
        f = parse_function("x - 1")
        assert newton(f, bad_guess, 1e-6).converged is False
        assert secant(f, bad_guess, 2.0, 1e-6).converged is False
        assert fixed_point(f, bad_guess, -0.5, 1e-6).converged is False


class TestNumericalReviewRegressions:
    def test_fixed_point_small_step_large_residual_fails(self):
        f = parse_function("x - 1")
        res = fixed_point(f, x0=1.005, alpha=-1e-4, eps=1e-6, max_iter=5)
        assert res.converged is False
        assert res.status == "failed"
        assert res.root is None
        assert res.residual is None
        assert res.iterations == 5

    @pytest.mark.parametrize("scale", [1e-14, 1e12])
    def test_newton_and_secant_scale_invariance(self, scale):
        f = lambda x: scale * (x**2 - 2.0)
        expected = math.sqrt(2.0)

        res_n = newton(f, 1.5, 1e-8, max_iter=50)
        assert res_n.converged is True
        assert res_n.root is not None
        assert math.isclose(res_n.root, expected, abs_tol=1e-7)

        res_s = secant(f, 1.0, 2.0, 1e-8, max_iter=50)
        assert res_s.converged is True
        assert res_s.root is not None
        assert math.isclose(res_s.root, expected, abs_tol=1e-7)

    def test_newton_and_secant_large_scale_near_flat_fail(self):
        f = lambda x: 1e12 * (x**2 + 1.0)

        res_n = newton(f, 1e-15, 1e-6, max_iter=20)
        assert res_n.converged is False
        assert res_n.root is None
        assert "derivative" in res_n.message.lower()

        res_s = secant(f, -1.0, 1.0 + 1e-14, 1e-6, max_iter=20)
        assert res_s.converged is False
        assert res_s.root is None
        assert "denominator" in res_s.message.lower()

    @pytest.mark.parametrize("scale", [1e-200, 1e200])
    def test_bisection_extreme_scale_sign_comparison(self, scale):
        f = lambda x: scale * (x - 1.25)
        res = bisection(f, 0.0, 2.0, 1e-8, max_iter=100)
        assert res.converged is True
        assert res.root is not None
        assert math.isclose(res.root, 1.25, abs_tol=1e-7)

    def test_bisection_tiny_scale_same_sign_fails(self):
        f = lambda x: 1e-200 * (x**2 + 1.0)
        res = bisection(f, -1.0, 1.0, 1e-6, max_iter=100)
        assert res.converged is False
        assert res.root is None
        assert "same sign" in res.message.lower()
