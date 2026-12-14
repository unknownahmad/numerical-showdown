"""Tests for restricted AST expression parsing and safe evaluation in math_utils.py."""

import math
import pytest

from math_utils import (
    ExpressionError,
    get_derivative,
    parse_function,
    safe_evaluate,
    validate_expression,
)


class TestValidExpressions:
    def test_arithmetic_and_precedence(self):
        f = parse_function("(x**3 - 2*x + 4) / 2 + (x % 3) - (-x)")
        assert math.isclose(f(2.0), (8.0 - 4.0 + 4.0) / 2.0 + 2.0 + 2.0)

    def test_constants_and_functions(self):
        f = parse_function("sin(pi * x) + cos(0) + exp(0) + log(e) + sqrt(9) + tan(0)")
        assert math.isclose(f(0.5), 1.0 + 1.0 + 1.0 + 1.0 + 3.0 + 0.0, rel_tol=1e-12)


class TestRejectedExpressions:
    @pytest.mark.parametrize(
        "bad_expr",
        [
            "",
            "   ",
            "x**3 +",
            "__import__('os').system('ls')",
            "import math",
            "x.__class__",
            "abs(x)",
            "eval('x')",
            "y + 1",
            "sin + x",
            "sin(cos)",
            "sin(x, 1)",
            "sin(x=1)",
            "x // 2",
            "x ^ 2",
            "x == 1",
            "True + x",
            "[x][0]",
        ],
    )
    def test_unsafe_or_invalid_expressions_raise(self, bad_expr):
        with pytest.raises(ExpressionError):
            validate_expression(bad_expr)
        with pytest.raises(ExpressionError):
            parse_function(bad_expr)


class TestDomainAndNumericalSafety:
    def test_division_by_zero(self):
        f = parse_function("1 / x")
        with pytest.raises(ZeroDivisionError):
            f(0.0)
        val, err = safe_evaluate(f, 0.0)
        assert val is None
        assert err is not None and "Division by zero" in err

    def test_modulo_by_zero(self):
        f = parse_function("x % 0")
        val, err = safe_evaluate(f, 2.0)
        assert val is None
        assert err is not None

    def test_invalid_logarithm_and_sqrt(self):
        f_log = parse_function("log(x) - 1")
        for bad_x in (0.0, -1.0):
            val, err = safe_evaluate(f_log, bad_x)
            assert val is None
            assert err is not None

        f_sqrt = parse_function("sqrt(x)")
        val, err = safe_evaluate(f_sqrt, -4.0)
        assert val is None
        assert err is not None

    def test_complex_power_rejected(self):
        f = parse_function("x**0.5")
        val, err = safe_evaluate(f, -1.0)
        assert val is None
        assert err is not None

    def test_overflow_rejected(self):
        f = parse_function("exp(x)")
        val, err = safe_evaluate(f, 1000.0)
        assert val is None
        assert err is not None

    def test_nan_and_inf_inputs_rejected(self):
        f = parse_function("x + 1")
        for bad_x in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError):
                f(bad_x)
            val, err = safe_evaluate(f, bad_x)
            assert val is None
            assert err is not None

    def test_get_derivative_accuracy_and_domain_guard(self):
        f = parse_function("x**3 - 2*x")
        assert math.isclose(get_derivative(f, 2.0), 10.0, rel_tol=1e-6)

        f_log = parse_function("log(x)")
        with pytest.raises(ValueError):
            get_derivative(f_log, 0.0)
