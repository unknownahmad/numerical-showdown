# The Numerical Showdown

An interactive Streamlit and Plotly benchmarking dashboard for comparing classical root-finding algorithms ($f(x) = 0$) from first principles, built with a restricted AST expression parser, structured convergence validation, and transparent reporting.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)
[![CI](https://github.com/unknownahmad/numerical-showdown/actions/workflows/ci.yml/badge.svg)](https://github.com/unknownahmad/numerical-showdown/actions/workflows/ci.yml)

---

## Overview

Root-finding algorithms behave very differently depending on the equation, initial guesses, bracket endpoints, derivative flatness, and relaxation parameters. Choosing a method solely on asymptotic convergence order can be misleading when local starting conditions cause divergence, oscillation, or domain errors.

**Numerical Showdown** lets users enter arbitrary scalar mathematical functions (or choose from six diagnostic presets), execute **Bisection**, **Newton-Raphson**, **Secant**, and **Fixed-Point Iteration** side by side under identical inputs, and inspect:

- Whether each method genuinely converged or failed (with an explicit failure reason rather than silent fallback values).
- Iteration counts, residuals $|f(x^*)|$, and repeated-run median execution times.
- Interactive Plotly convergence curves ($\log_{10}(\text{error})$ vs. iteration and elapsed time), function plots with root markers, and converged performance comparisons.
- A condition-aware recommendation summary and a downloadable Markdown analysis report.

---

## Screenshots

### Main Dashboard, KPI Summary & Comparison Table
![Main Dashboard Overview](screenshots/dashboard_overview.png)

### Interactive Convergence Analysis
![Convergence Analysis Charts](screenshots/convergence_charts.png)

### Function Plot & Converged Root Estimates
![Function Plot and Converged Roots](screenshots/function_and_roots.png)

### Detailed Analysis Report & Markdown Export
![Detailed Analysis Report](screenshots/detailed_report.png)

---

## Features

- **Custom Dark-Themed Dashboard:** Sidebar controls for preset selection, `f(x) = 0` expression input, bracket `[a, b]`, initial guesses `x₀` / `x₁`, tolerance `ε`, Fixed-Point relaxation `α`, `max_iter`, and per-method toggles.
- **Six Diagnostic Presets:** Pre-configured test equations spanning clean convergence (`x³ − x − 2`, `cos(x) − x`), multi-root brackets (`eˣ − 3x`), Fixed-Point divergence (`x² − 2x − 3`), slow triple-root convergence (`x³`), and domain-restricted brackets (`log(x) − 1`).
- **Four First-Principles Solvers:** Implemented directly in Python without delegating root-finding to SciPy, returning a structured `SolverResult` dataclass.
- **Fair Benchmarking & Guardrails:** Separates the representative convergence trace from repeated timing runs, excludes failed methods from rankings, and flags sub-millisecond timer jitter.
- **Interactive Plotly Visualizations:** Error vs. Iterations, Error vs. Time, `f(x)` with bracket bounds and converged roots, and Execution Time / Iteration Count bar charts.
- **Structured Analysis Report:** Generates an 8-section Markdown report consistent with the dashboard and provides a one-click `.md` download.

---

## Supported Numerical Methods

All four algorithms are implemented in [`solvers.py`](solvers.py) and return a `SolverResult` containing `root`, `converged`, `iterations`, `history`, `time_history`, `elapsed_ms`, `residual`, `status`, and `message`.

### 1. Bisection
- **Purpose:** Bracketing method that repeatedly halves an interval $[a, b]$ containing a sign change.
- **Update Rule:** $c = \frac{a + b}{2}$, selecting $[a, c]$ if $f(a)$ and $f(c)$ have opposite signs, otherwise $[c, b]$.
- **Inputs:** Bracket endpoints $a < b$, tolerance $\varepsilon > 0$, maximum iterations.
- **Assumptions:** $f$ must be continuous on $[a, b]$ and finite at endpoints, with $f(a)$ and $f(b)$ having opposite signs (unless an endpoint is already an exact root).
- **Advantages:** Reliable linear convergence (bracket half-width halves every step) when continuity and sign-change conditions hold; uses direct sign comparisons (`_same_sign` / `_opposite_sign`) to avoid floating-point product underflow or overflow.
- **Limitations:** Slower linear convergence ($O(\log \frac{b-a}{\varepsilon})$); cannot locate even-multiplicity roots without a sign change; continuity on $[a, b]$ cannot be proven solely from endpoint evaluations.

### 2. Newton-Raphson
- **Purpose:** Open method using local tangent-line approximations to locate a root from a single starting point.
- **Update Rule:** $x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}$
- **Inputs:** Initial guess $x_0$, tolerance $\varepsilon > 0$, maximum iterations.
- **Assumptions:** $f$ is differentiable near the root and $f'(x_n)$ remains non-zero along the iterates.
- **Advantages:** Quadratic local convergence near simple roots when started sufficiently close.
- **Limitations:** Only locally convergent; can diverge, stagnate, or fail when $|f'(x_n)|$ is near zero relative to $|f(x_n)|$. In this codebase, $f'(x)$ is approximated numerically via central finite differences ($h = 10^{-7}$).

### 3. Secant Method
- **Purpose:** Open method approximating the derivative from two consecutive function evaluations.
- **Update Rule:** $x_{n+1} = x_n - f(x_n)\,\frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}$
- **Inputs:** Two distinct initial guesses $x_0 \neq x_1$, tolerance $\varepsilon > 0$, maximum iterations.
- **Assumptions:** $f(x_n) \neq f(x_{n-1})$ along iterates and starting points lie sufficiently close to a root.
- **Advantages:** Superlinear local convergence ($\approx 1.618$) without computing derivatives.
- **Limitations:** Not globally guaranteed to converge; stalls if $f(x_n) - f(x_{n-1})$ becomes too small relative to $\max(|f(x_n)|, |f(x_{n-1})|)$.

### 4. Fixed-Point Iteration
- **Purpose:** Reformulates $f(x) = 0$ as $x = g(x)$ using a relaxation parameter $\alpha \neq 0$.
- **Update Rule:** $x_{n+1} = g(x_n) = x_n + \alpha\,f(x_n)$
- **Inputs:** Initial guess $x_0$, relaxation parameter $\alpha \neq 0$, tolerance $\varepsilon > 0$, maximum iterations.
- **Assumptions:** Satisfies a local contraction condition $|g'(x^*)| = |1 + \alpha\,f'(x^*)| < 1$ near the root $x^*$.
- **Advantages:** Simple update rule when a suitable contraction factor $\alpha$ is chosen.
- **Limitations:** Sensitive to $\alpha$ and $x_0$; diverges or oscillates when $|1 + \alpha\,f'(x^*)| \ge 1$. Requires both step size $|x_{n+1} - x_n| < \varepsilon$ and residual $|f(x_{n+1})| \le \varepsilon$ (unless $f(x_{n+1}) = 0$) so small $|\alpha|$ values do not produce false convergence.

---

## How the Benchmarking System Works

Benchmarking is coordinated by `run_benchmark` and `summarize_benchmark` in [`app.py`](app.py):

1. **Separated Trace and Timing Runs:** Each selected method runs once to capture its representative `SolverResult` (`converged`, `root`, `residual`, `iters`, `history`, `t_history`, `reason`), followed by repeated identical runs (`DEFAULT_TIMING_RUNS = 7` total runs per method) using `time.perf_counter()`. Convergence histories are never mixed across repeated runs.
2. **Median Runtime Aggregation:** The reported runtime is the median (`statistics.median`) of valid, finite, non-negative timing samples. If no valid timing measurement exists, `elapsed_ms` remains `None` and is rendered as `—` / `unavailable` rather than fabricated.
3. **Converged-Only Rankings:** `Fewest Iterations`, `★ FEWEST ITERS`, `Fastest Median Runtime`, and `Lowest |f(root)|` rank **only** methods that converged. Failed methods remain visible in the status cards, comparison table, and report, but never compete in winner rankings.
4. **Iterations vs. Speed Distinction:** Iteration count and median execution time are tracked and displayed as separate metrics.
5. **Sub-Millisecond Noise Caveat:** When any converged method runs faster than `0.1 ms`, the dashboard and report display a timing jitter warning noting that single-function microsecond differences are sensitive to Python interpreter and OS scheduling noise.

---

## How the Recommendation Engine Works

`generate_recommendation` in [`app.py`](app.py) combines input-condition inspection (`_assess_method_conditions`), converged-only filtering, theoretical characteristics, and observed benchmark outcomes:

- **Input Eligibility Assessment:** Checks bracket ordering and endpoint signs for Bisection (noting continuity is assumed), finite-difference $f'(x_0)$ for Newton, distinct valid points with $f(x_1) \neq f(x_0)$ for Secant, and $\alpha \neq 0$ plus estimated local contraction $|1 + \alpha\,f'(x_0)|$ for Fixed-Point.
- **Converged-Only Selection:** Failed methods are never recommended. If zero methods converge, the engine returns `best = None` and explains why instead of inventing a winner.
- **Selection Among Converged Methods:** If one method converges, it is selected with its observed outcome and caveats. When multiple methods converge, Newton and Secant are compared first (preferring Newton when `Newton.iters <= Secant.iters`, otherwise Secant), falling back to Bisection and then Fixed-Point. Fixed-Point is not recommended merely because $f(x)$ appears smooth.
- **Transparent Reporting:** Separates **observed outcomes** (iterations, median runtime, residual, and whether Bisection also converged as a bracketed fallback), **theoretical suitability**, and **risks/limitations** (including warnings when different methods converge to distinct roots on multi-root functions such as `exp(x) - 3*x`).

---

## Mathematical Reliability & Safe Expression Parsing

[`math_utils.py`](math_utils.py) avoids Python `eval()` completely by validating and evaluating expressions directly over a restricted AST:

- **Allowed Constructs:** Binary operators (`+`, `-`, `*`, `/`, `**`, `%`), unary operators (`+`, `-`), parentheses, variable `x`, finite real numeric literals, constants `pi` and `e`, and single-argument calls to `sin`, `cos`, `tan`, `exp`, `log`, and `sqrt`.
- **Rejected Constructs:** Empty strings, syntax errors, imports, attribute access, subscripts, booleans, unknown variables, uncalled function names (e.g., `sin + x` or `sin(cos)`), arbitrary function calls, and unsupported operators (`//`, `^`, comparisons). Violations raise `ExpressionError`.
- **Numerical Safeguards:** `safe_evaluate` and `get_derivative` catch division/modulo by zero, domain errors (`log(x <= 0)`, `sqrt(x < 0)`), complex powers, overflows, and non-finite (`NaN`/`Inf`) results. All four solvers validate finite `eps > 0`, integer `max_iter >= 1`, finite initial guesses, scale-invariant relative derivative/denominator thresholds (`1e-12 * |f(x)|` with a `1e-300` floor), divergence bounds (`|x| > 1e12`), and 15-step non-decreasing stagnation detection.

---

## Project Architecture

```text
numerical-showdown/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI (py_compile + pytest)
├── .streamlit/
│   └── config.toml                      # Dark navy/purple Streamlit theme config
├── screenshots/
│   ├── convergence_charts.png           # Error vs. Iterations & Error vs. Time
│   ├── dashboard_overview.png           # Main dashboard, cards, KPIs, table
│   ├── detailed_report.png              # 8-section Markdown report & download
│   └── function_and_roots.png           # f(x) curve with converged root markers
├── tests/
│   ├── test_benchmark_and_report.py     # Benchmarking, recommendation, chart & report tests
│   ├── test_math_utils.py               # AST parser, domain safety & derivative tests
│   └── test_solvers.py                  # Normal, edge-case & scale-invariance solver tests
├── app.py                               # Streamlit UI, Plotly charts, benchmarking & reporting
├── gui.py                               # Legacy Tkinter GUI (retained as unsupported reference)
├── math_utils.py                        # Restricted AST expression parser & safe evaluation
├── requirements.txt                     # Direct runtime Python dependencies
├── solvers.py                           # Bisection, Newton, Secant, Fixed-Point + SolverResult
└── README.md
```

- **`app.py`:** Entry point for the Streamlit web application. Wires sidebar inputs to `validate_inputs`, executes `run_benchmark`, computes `summarize_benchmark` and `generate_recommendation`, and renders KPI cards, the comparison table, Plotly tabs, and the downloadable Markdown report.
- **`solvers.py`:** Pure-Python root-finding engine (`bisection`, `newton`, `secant`, `fixed_point`) returning `SolverResult` instances.
- **`math_utils.py`:** AST validation (`validate_expression`), AST evaluation (`parse_function`), `safe_evaluate`, and central finite-difference `get_derivative`.
- **`tests/`:** `pytest` suite covering AST safety, numerical domain handling, solver convergence/failure modes, benchmarking, recommendations, charts, and report generation.
- **`.streamlit/`:** Theme configuration (`config.toml`) preserving the `#09090f` / `#13131f` / `#a78bfa` dark palette.
- **`gui.py`:** Original desktop Tkinter interface kept temporarily as a legacy reference (not compatible with the current `SolverResult` API).

---

## Installation

Clone the repository and install the runtime dependencies listed in [`requirements.txt`](requirements.txt):

```bash
git clone https://github.com/unknownahmad/numerical-showdown.git
cd numerical-showdown
pip install -r requirements.txt
```

To run the test suite locally as well, install `pytest`:

```bash
pip install pytest
```

---

## Running Locally

Start the Streamlit web application with:

```bash
streamlit run app.py
```

Streamlit will print a local URL (typically `http://localhost:8501`) to open in your browser.

---

## Running Tests

Run the syntax check and complete `pytest` suite from the repository root:

```bash
python -m py_compile app.py solvers.py math_utils.py
pytest -v
```

---

## Known Limitations

- **Sub-Millisecond Timing Noise:** Individual solver runs often complete in tens of microseconds (`< 0.1 ms`), so median timings remain sensitive to Python interpreter and OS scheduling jitter.
- **Finite-Difference Derivatives:** `newton` and local diagnostic checks in `generate_recommendation` approximate $f'(x)$ numerically using a fixed step $h = 10^{-7}$ rather than symbolic differentiation.
- **Continuity Assumption in Bisection:** Endpoint sign checks cannot verify continuity across the entire interval $[a, b]$ (e.g., functions with jump discontinuities or vertical asymptotes inside $[a, b]$).
- **Scalar Real Evaluation:** `parse_function` evaluates scalar real `float` values via Python's `math` module rather than vectorized NumPy arrays or complex numbers.
- **Legacy Reference File:** `gui.py` remains in the repository as an unmaintained Tkinter reference and is incompatible with the `SolverResult` return structure in `solvers.py`.

---

## Technologies Used

- **Python 3.10+** (verified on Python 3.14 locally and Python 3.12 in CI)
- **Streamlit** — Interactive web dashboard and session state management
- **Plotly** — Interactive convergence, function, and benchmark charts
- **NumPy & Pandas** — Plot grid sampling, summary statistics, and comparison tables
- **pytest** — Automated unit, regression, and integration testing
- **GitHub Actions** — Continuous integration on pushes and pull requests to `main`
