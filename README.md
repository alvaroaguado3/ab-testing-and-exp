# A/B Testing & Experimentation: A Practitioner's Guide

> **Built for data scientists and product teams** at technology companies who want to run rigorous, statistically sound experiments — not cargo-cult testing.

---

## Why This Repo Exists

Most A/B testing tutorials stop at "run a t-test and check if p < 0.05." That's dangerous. The actual literature — from Netflix, LinkedIn, Microsoft, Airbnb, and Booking.com — shows that naive experimentation leads to:

- **False positive rates of 60%+** when teams peek at results early (Johari et al., 2017)
- **Massive underpowering** when sample sizes are guessed instead of calculated
- **Network interference** invalidating entire experiments in social products
- **Novelty effects** inflating short-term metrics that decay to baseline

This repo gives you the tools to do it right.

---

## Repository Structure

```
ab-testing-experimentation/
├── README.md
├── requirements.txt
│
├── docs/                          # Conceptual documentation
│   ├── 01_statistical_foundations.md
│   ├── 02_experimental_design.md
│   ├── 03_common_pitfalls.md
│   ├── 04_advanced_methods.md
│   └── 05_tech_company_case_studies.md
│
├── data/                          # Synthetic datasets
│   ├── generate_data.py           # Reproducible data generation
│   ├── ecommerce_experiment.csv   # E-commerce CTR / conversion experiment
│   ├── saas_retention.csv         # SaaS feature impact on retention
│   ├── feed_ranking.csv           # Social feed algorithm experiment
│   └── pricing_experiment.csv     # Pricing page layout experiment
│
├── src/ab_testing/                # Core Python library (no scipy required)
│   ├── __init__.py
│   ├── stats.py                   # Z-test, t-test, chi-square from scratch
│   ├── power.py                   # Sample size & power calculations
│   ├── bayesian.py                # Beta-Binomial conjugate model
│   ├── sequential.py              # Sequential testing & alpha spending
│   ├── cuped.py                   # CUPED variance reduction
│   └── bandit.py                  # Thompson Sampling multi-armed bandit
│
├── notebooks/
│   ├── 01_frequentist_ab_test.ipynb      # Core frequentist framework
│   ├── 02_bayesian_ab_test.ipynb         # Bayesian approach with Beta priors
│   ├── 03_sample_size_power.ipynb        # Power analysis deep dive
│   ├── 04_sequential_testing.ipynb       # Peeking problem & SPRT
│   ├── 05_cuped_variance_reduction.ipynb # Microsoft's CUPED technique
│   ├── 06_multi_armed_bandits.ipynb      # Exploration vs. exploitation
│   └── 07_case_studies.ipynb             # Netflix, Airbnb, LinkedIn, Uber
│
└── app/
    └── index.html                 # Interactive A/B testing dashboard
```

---

## Quick Start

```bash
# Clone and set up
git clone https://github.com/yourorg/ab-testing-experimentation
cd ab-testing-experimentation

pip install -r requirements.txt

# Generate synthetic data
python data/generate_data.py

# Open the interactive app
open app/index.html

# Run notebooks
jupyter lab notebooks/
```

---

## Core Concepts Covered

### 1. Frequentist Testing
- Two-sample z-test for proportions (CTR, conversion rate)
- Welch's t-test for continuous metrics (revenue, session time)
- Chi-square test for categorical outcomes
- Effect size calculation (Cohen's h, Cohen's d)

### 2. Statistical Power & Sample Size
- Type I error (α) and Type II error (β) tradeoffs
- Minimum detectable effect (MDE) sizing
- Practical significance vs. statistical significance

### 3. Bayesian A/B Testing
- Beta-Binomial conjugate model
- Posterior probability of B > A
- Expected loss framework
- Credible intervals vs. confidence intervals

### 4. Sequential Testing
- The peeking problem — why early stopping inflates false positives
- Sequential Probability Ratio Test (SPRT)
- Alpha spending functions (O'Brien-Fleming, Pocock)

### 5. CUPED (Controlled-experiment Using Pre-Experiment Data)
- Microsoft Research's variance reduction technique (Deng et al., 2013)
- Regression-based covariate adjustment
- Sensitivity improvements of 30-50% in practice

### 6. Multi-Armed Bandits
- Exploration vs. exploitation tradeoff
- Thompson Sampling with Beta priors
- When to use bandits vs. classical A/B tests

---

## Tech Company Use Cases

| Company | Problem | Method Used | Key Result |
|---------|---------|-------------|------------|
| **Netflix** | Test new UI layouts without tanking engagement | Holdout groups + CUPED | 2-3x sensitivity gain |
| **LinkedIn** | Feed algorithm ranking changes with network effects | Ego-cluster randomization | Eliminated interference bias |
| **Airbnb** | Pricing page layout on booking conversion | Bayesian testing with loss threshold | Faster decision-making |
| **Uber** | Surge pricing communication on rider retention | Sequential testing (SPRT) | Caught effect in 40% less time |
| **Booking.com** | Running 1000+ simultaneous experiments | Multiple testing correction (FDR) | Maintained 5% FDR at scale |

---

## Key References

- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments*. Cambridge University Press.
- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data. *WSDM 2013*.
- Johari, R., Pekelis, L., & Walsh, D. (2017). Always Valid Inference: Bringing Sequential Analysis to A/B Testing. *arXiv:1512.04922*.
- Kohavi, R., & Longbotham, R. (2017). Online Controlled Experiments and A/B Testing. *Encyclopedia of Machine Learning and Data Mining*.
- Scott, S. L. (2010). A Modern Bayesian Look at the Multi-Armed Bandit. *Applied Stochastic Models in Business and Industry*.
- Chapelle, O., & Li, L. (2011). An Empirical Evaluation of Thompson Sampling. *NeurIPS 2011*.

---

## License

MIT License — use freely, attribute where useful.
