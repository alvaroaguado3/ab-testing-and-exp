"""
ab_testing: A self-contained A/B testing library
================================================
No scipy dependency — all statistical functions implemented from scratch
using numpy and the math standard library.

Modules:
    stats       - Frequentist tests (z-test, t-test, chi-square)
    power       - Sample size and power calculations
    bayesian    - Beta-Binomial Bayesian model
    sequential  - Sequential testing (SPRT, alpha spending)
    cuped       - Variance reduction via pre-experiment data
    bandit      - Multi-armed bandit (Thompson Sampling)
"""

from .stats import ztest_proportions, ttest_welch, chi_square_test, cohens_h, cohens_d
from .power import sample_size_proportions, sample_size_means, compute_power
from .bayesian import BetaBinomialAB
from .sequential import sprt_proportions, alpha_spending_obrien_fleming
from .cuped import cuped_adjustment
from .bandit import ThompsonSamplingBandit

__version__ = "1.0.0"
__all__ = [
    "ztest_proportions", "ttest_welch", "chi_square_test", "cohens_h", "cohens_d",
    "sample_size_proportions", "sample_size_means", "compute_power",
    "BetaBinomialAB",
    "sprt_proportions", "alpha_spending_obrien_fleming",
    "cuped_adjustment",
    "ThompsonSamplingBandit",
]
