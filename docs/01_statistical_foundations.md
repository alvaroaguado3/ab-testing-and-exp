# Statistical Foundations for A/B Testing

## The Core Problem

You want to know if changing button color from blue to green increases conversion rate. You run the experiment for two weeks and find: blue converts at 4.8%, green at 5.2%. Is that real, or noise?

This document gives you the mathematical tools to answer that question rigorously.

---

## The Hypothesis Testing Framework

### Null and Alternative Hypotheses

- **H₀ (null)**: There is no difference between control and treatment. Any observed difference is due to random chance.
- **H₁ (alternative)**: There is a true difference. The treatment has a real effect.

We never "prove" H₁ is true. We collect evidence against H₀ being true and decide when that evidence is strong enough to reject it.

### Type I and Type II Errors

|  | H₀ is True | H₀ is False |
|--|------------|-------------|
| **Reject H₀** | Type I Error (False Positive) — rate: α | Correct ✓ |
| **Fail to Reject H₀** | Correct ✓ | Type II Error (False Negative) — rate: β |

Standard conventions:
- **α = 0.05**: We accept a 5% chance of false positives
- **β = 0.20**: We accept a 20% chance of false negatives (power = 1 - β = 80%)

These are business decisions, not mathematical laws. For high-stakes decisions (medical trials, major product launches), you'd set α = 0.01, power = 90%.

---

## The Z-Test for Proportions

Used when your metric is a binary outcome: did the user convert or not? Click or not?

### When to Use
- Metric: conversion rate, click-through rate, retention rate
- Sample size: large (n > 30 per group, ideally > 100)
- Observations: independent (no repeated measurements per user)

### The Math

Given control group with n_c observations and x_c conversions, treatment with n_t and x_t:

```
p_c = x_c / n_c      (control conversion rate)
p_t = x_t / n_t      (treatment conversion rate)

# Pooled proportion under H₀
p_pool = (x_c + x_t) / (n_c + n_t)

# Standard error of the difference
SE = sqrt(p_pool * (1 - p_pool) * (1/n_c + 1/n_t))

# Z-statistic
Z = (p_t - p_c) / SE

# P-value (two-tailed)
p_value = 2 * (1 - Φ(|Z|))
```

Where Φ is the standard normal CDF.

### Effect Size: Cohen's h

Cohen's h measures the effect size for proportions, correcting for the fact that differences near 0% or 100% are harder to detect:

```
h = 2 * arcsin(sqrt(p_t)) - 2 * arcsin(sqrt(p_c))
```

Interpretation: |h| < 0.2 (small), 0.2-0.5 (medium), > 0.5 (large)

---

## Welch's T-Test for Continuous Metrics

Used when your metric is continuous: revenue per user, session duration, pages per visit.

### Why Welch's (not Student's)?

Student's t-test assumes equal variances in both groups. Welch's t-test does not make this assumption and is nearly always preferred for A/B testing because:
1. There's no a priori reason variances must be equal
2. Welch's test has only slightly less power when variances are equal
3. Welch's test is much more accurate when variances differ

### The Math

```
# Group means and variances
x̄_c, s²_c, n_c = mean, variance, size of control
x̄_t, s²_t, n_t = mean, variance, size of treatment

# Standard error of the difference
SE = sqrt(s²_c/n_c + s²_t/n_t)

# t-statistic
t = (x̄_t - x̄_c) / SE

# Welch-Satterthwaite degrees of freedom
df = (s²_c/n_c + s²_t/n_t)² / ((s²_c/n_c)²/(n_c-1) + (s²_t/n_t)²/(n_t-1))
```

### Effect Size: Cohen's d

```
# Pooled standard deviation
s_pool = sqrt(((n_c-1)*s²_c + (n_t-1)*s²_t) / (n_c + n_t - 2))

d = (x̄_t - x̄_c) / s_pool
```

Interpretation: |d| < 0.2 (small), 0.2-0.5 (medium), > 0.5 (large)

---

## Confidence Intervals

A 95% confidence interval does NOT mean "there is a 95% probability the true effect is in this range." This is the single most common misinterpretation in statistics.

**Correct interpretation**: If we ran this experiment 100 times and computed a CI each time, approximately 95 of those intervals would contain the true effect.

**Practical meaning**: The CI gives you a range of plausible effect sizes, which matters enormously for decision-making. A statistically significant result with a CI of [+0.01%, +0.1%] tells a very different story from one with a CI of [+0.5%, +2.0%].

For a proportion difference:
```
CI = (p_t - p_c) ± z_{α/2} * SE
```

Where z_{0.025} = 1.96 for a 95% CI.

---

## The P-Value: What It Is and What It Is Not

**What p-value is**: The probability of observing a result as extreme as yours (or more extreme) assuming H₀ is true.

**What p-value is NOT**:
- The probability H₀ is true
- The probability your result is due to chance
- A measure of effect size or practical importance
- Guaranteed to replicate

A p-value of 0.03 with n=1,000,000 users may reflect an effect so tiny it's operationally meaningless. A p-value of 0.07 with n=200 may reflect a large effect you simply didn't have power to detect.

**Always report effect size alongside p-value.**

---

## Multiple Testing Problem

If you test 20 independent hypotheses with α = 0.05, you'd expect 1 false positive by chance alone. This is Booking.com's reality — they run 1,000+ simultaneous tests.

### Bonferroni Correction
Divide α by the number of tests: α_corrected = α/m

Conservative but simple. Use when m is small.

### Benjamini-Hochberg (FDR Control)
Controls the False Discovery Rate (expected proportion of false positives among rejections) rather than the Family-Wise Error Rate. More powerful than Bonferroni when m is large.

Procedure:
1. Sort p-values: p_(1) ≤ p_(2) ≤ ... ≤ p_(m)
2. Find largest k where p_(k) ≤ k * α / m
3. Reject all H₀ for i = 1, ..., k

**Industry practice**: Large tech companies (Booking.com, Google) use FDR control at scale.

---

## References

- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments*. Cambridge University Press. — The definitive industry reference.
- Ioannidis, J. P. A. (2005). Why Most Published Research Findings Are False. *PLOS Medicine*. — Sobering read on false discovery rates in science.
- Gelman, A., & Loken, E. (2014). The Statistical Crisis in Science. *American Scientist*. — On p-hacking and researcher degrees of freedom.
