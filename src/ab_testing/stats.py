"""
Frequentist Statistical Tests
==============================
Implements z-test for proportions, Welch's t-test for means,
and chi-square test. All p-values computed using the standard
normal CDF via math.erf (no scipy dependency).

References:
    Kohavi et al. (2020), Trustworthy Online Controlled Experiments
    Welch, B.L. (1947), The generalization of Student's problem
"""

import math
import numpy as np
from dataclasses import dataclass
from typing import Optional


# ──────────────────────────────────────────────
# Normal distribution utilities (no scipy)
# ──────────────────────────────────────────────

def normal_cdf(z: float) -> float:
    """Cumulative distribution function of the standard normal N(0,1)."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def normal_sf(z: float) -> float:
    """Survival function (upper tail) of the standard normal."""
    return 1 - normal_cdf(z)


def normal_ppf(p: float) -> float:
    """
    Percent point function (inverse CDF) of the standard normal.
    Uses Beasley-Springer-Moro approximation.
    """
    if p <= 0 or p >= 1:
        raise ValueError(f"p must be in (0, 1), got {p}")
    # Rational approximation (Abramowitz & Stegun 26.2.17)
    a = [0, -3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [0, -5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]
    d = [7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00]

    p_low = 0.02425
    p_high = 1 - p_low

    if p_low <= p <= p_high:
        q = p - 0.5
        r = q * q
        return (q * (((((a[1]*r+a[2])*r+a[3])*r+a[4])*r+a[5])*r+a[6]) /
                (((((b[1]*r+b[2])*r+b[3])*r+b[4])*r+b[5])*r+1))
    elif p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)


def t_cdf(t: float, df: float) -> float:
    """
    CDF of the t-distribution using the regularized incomplete beta function.
    Accurate for df > 1.
    """
    x = df / (df + t**2)
    # regularized incomplete beta via continued fraction (Numerical Recipes)
    ib = _regularized_beta(x, df / 2, 0.5)
    if t >= 0:
        return 1 - 0.5 * ib
    else:
        return 0.5 * ib


def _regularized_beta(x: float, a: float, b: float, max_iter: int = 200,
                      tol: float = 1e-8) -> float:
    """Regularized incomplete beta function I_x(a, b) via continued fraction."""
    if x < 0 or x > 1:
        raise ValueError("x must be in [0,1]")
    if x == 0:
        return 0.0
    if x == 1:
        return 1.0

    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a

    # Use symmetry for better convergence
    if x > (a + 1) / (a + b + 2):
        return 1 - _regularized_beta(1 - x, b, a)

    # Lentz's continued fraction method
    tiny = 1e-30
    f = tiny
    C = f
    D = 0.0
    for m in range(max_iter):
        for mm in [0, 1]:
            if m == 0 and mm == 0:
                d = 1.0
            elif mm == 0:
                d = m * (b - m) * x / ((a + 2*m - 1) * (a + 2*m))
            else:
                d = -(a + m) * (a + b + m) * x / ((a + 2*m) * (a + 2*m + 1))
            D = 1 + d * D
            if abs(D) < tiny:
                D = tiny
            D = 1 / D
            C = 1 + d / C
            if abs(C) < tiny:
                C = tiny
            f *= C * D
            if abs(C * D - 1) < tol:
                return front * f
    return front * f  # may not have converged


# ──────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────

@dataclass
class TestResult:
    """Container for hypothesis test results."""
    statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    effect_size: float
    effect_size_name: str
    reject_h0: bool
    alpha: float
    n_control: int
    n_treatment: int
    metric_control: float
    metric_treatment: float
    lift_absolute: float
    lift_relative: float
    test_name: str

    def __str__(self):
        sig = "SIGNIFICANT ✓" if self.reject_h0 else "NOT significant ✗"
        return (
            f"\n{'='*55}\n"
            f"  {self.test_name}\n"
            f"{'='*55}\n"
            f"  n_control:   {self.n_control:,}\n"
            f"  n_treatment: {self.n_treatment:,}\n"
            f"  Control:     {self.metric_control:.4f}\n"
            f"  Treatment:   {self.metric_treatment:.4f}\n"
            f"  Lift (abs):  {self.lift_absolute:+.4f}\n"
            f"  Lift (rel):  {self.lift_relative:+.2%}\n"
            f"  {self.effect_size_name}: {self.effect_size:.3f}\n"
            f"  Statistic:   {self.statistic:.4f}\n"
            f"  p-value:     {self.p_value:.4f}\n"
            f"  95% CI:      [{self.ci_lower:+.4f}, {self.ci_upper:+.4f}]\n"
            f"  α = {self.alpha}:  {sig}\n"
            f"{'='*55}"
        )


# ──────────────────────────────────────────────
# Z-test for proportions
# ──────────────────────────────────────────────

def ztest_proportions(
    n_control: int, x_control: int,
    n_treatment: int, x_treatment: int,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> TestResult:
    """
    Two-sample z-test for the difference in proportions.

    Suitable for binary metrics (conversion rate, CTR, retention).
    Uses pooled standard error under H₀.

    Parameters
    ----------
    n_control, x_control : int
        Sample size and number of successes in control group.
    n_treatment, x_treatment : int
        Sample size and number of successes in treatment group.
    alpha : float
        Significance level (default 0.05).
    alternative : str
        'two-sided' (default), 'greater', 'less'.

    Returns
    -------
    TestResult

    References
    ----------
    Fleiss, J.L., Levin, B., & Paik, M.C. (2003).
    Statistical Methods for Rates and Proportions, 3rd ed.
    """
    p_c = x_control / n_control
    p_t = x_treatment / n_treatment
    diff = p_t - p_c

    # Pooled proportion under H₀
    p_pool = (x_control + x_treatment) / (n_control + n_treatment)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))

    if se == 0:
        raise ValueError("Standard error is zero — check your inputs.")

    z = diff / se

    # P-value
    if alternative == 'two-sided':
        p_value = 2 * normal_sf(abs(z))
        z_crit = normal_ppf(1 - alpha / 2)
    elif alternative == 'greater':
        p_value = normal_sf(z)
        z_crit = normal_ppf(1 - alpha)
    else:  # less
        p_value = normal_cdf(z)
        z_crit = normal_ppf(1 - alpha)

    # Confidence interval (use unpooled SE for CI)
    se_ci = math.sqrt(p_c * (1 - p_c) / n_control + p_t * (1 - p_t) / n_treatment)
    z_ci = normal_ppf(1 - alpha / 2)
    ci_lower = diff - z_ci * se_ci
    ci_upper = diff + z_ci * se_ci

    # Effect size: Cohen's h
    h = cohens_h(p_c, p_t)

    return TestResult(
        statistic=z, p_value=p_value,
        ci_lower=ci_lower, ci_upper=ci_upper,
        effect_size=h, effect_size_name="Cohen's h",
        reject_h0=(p_value < alpha),
        alpha=alpha,
        n_control=n_control, n_treatment=n_treatment,
        metric_control=p_c, metric_treatment=p_t,
        lift_absolute=diff,
        lift_relative=diff / p_c if p_c > 0 else float('nan'),
        test_name="Two-Sample Z-Test for Proportions"
    )


# ──────────────────────────────────────────────
# Welch's T-test for means
# ──────────────────────────────────────────────

def ttest_welch(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> TestResult:
    """
    Welch's t-test for the difference in means (unequal variances).

    Preferred over Student's t-test for A/B testing because it does
    not assume equal group variances.

    Parameters
    ----------
    control, treatment : array-like
        Observed values for each group. NaN values are ignored.
    alpha : float
        Significance level.
    alternative : str
        'two-sided', 'greater', or 'less'.

    Returns
    -------
    TestResult

    References
    ----------
    Welch, B.L. (1947). The generalization of "Student's" problem when
    several different population variances are involved. Biometrika.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    c = c[~np.isnan(c)]
    t = t[~np.isnan(t)]

    n_c, n_t = len(c), len(t)
    mean_c, mean_t = c.mean(), t.mean()
    var_c, var_t = c.var(ddof=1), t.var(ddof=1)

    diff = mean_t - mean_c

    se = math.sqrt(var_c / n_c + var_t / n_t)
    if se == 0:
        raise ValueError("Standard error is zero.")

    stat = diff / se

    # Welch-Satterthwaite degrees of freedom
    df = (var_c / n_c + var_t / n_t) ** 2 / (
        (var_c / n_c) ** 2 / (n_c - 1) + (var_t / n_t) ** 2 / (n_t - 1)
    )

    # P-value from t-distribution
    if alternative == 'two-sided':
        p_value = 2 * (1 - t_cdf(abs(stat), df))
    elif alternative == 'greater':
        p_value = 1 - t_cdf(stat, df)
    else:
        p_value = t_cdf(stat, df)

    # Confidence interval
    t_crit = _t_ppf(1 - alpha / 2, df)
    ci_lower = diff - t_crit * se
    ci_upper = diff + t_crit * se

    # Effect size: Cohen's d (pooled SD)
    d = cohens_d(c, t)

    return TestResult(
        statistic=stat, p_value=p_value,
        ci_lower=ci_lower, ci_upper=ci_upper,
        effect_size=d, effect_size_name="Cohen's d",
        reject_h0=(p_value < alpha),
        alpha=alpha,
        n_control=n_c, n_treatment=n_t,
        metric_control=mean_c, metric_treatment=mean_t,
        lift_absolute=diff,
        lift_relative=diff / abs(mean_c) if mean_c != 0 else float('nan'),
        test_name="Welch's T-Test for Means"
    )


def _t_ppf(p: float, df: float) -> float:
    """Inverse CDF of t-distribution via Newton-Raphson on t_cdf."""
    # Initial guess using normal approximation
    x = normal_ppf(p)
    for _ in range(50):
        fx = t_cdf(x, df) - p
        # Derivative: t PDF
        c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2))
        c /= math.sqrt(df * math.pi)
        fpx = c * (1 + x**2 / df) ** (-(df + 1) / 2)
        if fpx < 1e-15:
            break
        x_new = x - fx / fpx
        if abs(x_new - x) < 1e-10:
            return x_new
        x = x_new
    return x


# ──────────────────────────────────────────────
# Chi-square test of independence
# ──────────────────────────────────────────────

def chi_square_test(
    contingency_table: np.ndarray,
    alpha: float = 0.05
) -> dict:
    """
    Pearson chi-square test of independence.

    Parameters
    ----------
    contingency_table : 2D array
        Observed frequency table (rows = groups, cols = outcomes).
    alpha : float

    Returns
    -------
    dict with keys: statistic, p_value, df, expected, reject_h0
    """
    O = np.asarray(contingency_table, dtype=float)
    n = O.sum()
    row_sums = O.sum(axis=1, keepdims=True)
    col_sums = O.sum(axis=0, keepdims=True)
    E = row_sums * col_sums / n

    chi2 = float(((O - E) ** 2 / E).sum())
    df = (O.shape[0] - 1) * (O.shape[1] - 1)

    # Chi-square CDF via regularized gamma function
    p_value = 1 - _chi2_cdf(chi2, df)

    return {
        'statistic': chi2,
        'p_value': p_value,
        'df': df,
        'expected': E,
        'reject_h0': p_value < alpha,
        'alpha': alpha
    }


def _chi2_cdf(x: float, k: float) -> float:
    """CDF of chi-squared distribution with k degrees of freedom."""
    return _regularized_gamma_lower(k / 2, x / 2)


def _regularized_gamma_lower(a: float, x: float, max_iter: int = 200,
                               tol: float = 1e-8) -> float:
    """Regularized lower incomplete gamma function P(a, x)."""
    if x < 0:
        return 0.0
    if x == 0:
        return 0.0
    if x < a + 1:
        # Series representation
        lga = math.lgamma(a)
        ap = a
        delta = 1.0 / a
        total = delta
        for _ in range(max_iter):
            ap += 1
            delta *= x / ap
            total += delta
            if abs(delta) < tol * abs(total):
                break
        return total * math.exp(-x + a * math.log(x) - lga)
    else:
        # Continued fraction
        lga = math.lgamma(a)
        b = x + 1 - a
        c = 1e30
        d = 1 / b
        f = d
        for i in range(1, max_iter + 1):
            an = -i * (i - a)
            b += 2
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1 / d
            delta = d * c
            f *= delta
            if abs(delta - 1) < tol:
                break
        return 1 - math.exp(-x + a * math.log(x) - lga) * f


# ──────────────────────────────────────────────
# Effect size measures
# ──────────────────────────────────────────────

def cohens_h(p1: float, p2: float) -> float:
    """
    Cohen's h effect size for the difference between two proportions.
    Accounts for the non-linearity of proportion differences.
    h = 2 * arcsin(sqrt(p2)) - 2 * arcsin(sqrt(p1))
    """
    phi1 = 2 * math.asin(math.sqrt(p1))
    phi2 = 2 * math.asin(math.sqrt(p2))
    return phi2 - phi1


def cohens_d(control: np.ndarray, treatment: np.ndarray) -> float:
    """
    Cohen's d effect size for the difference between two group means.
    Uses pooled standard deviation.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    c = c[~np.isnan(c)]
    t = t[~np.isnan(t)]
    n_c, n_t = len(c), len(t)
    s_pool = math.sqrt(
        ((n_c - 1) * c.var(ddof=1) + (n_t - 1) * t.var(ddof=1)) / (n_c + n_t - 2)
    )
    if s_pool == 0:
        return 0.0
    return (t.mean() - c.mean()) / s_pool
