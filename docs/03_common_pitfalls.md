# Common Pitfalls in A/B Testing

These are the failure modes that waste millions of dollars and invalidate months of work. Every major tech company has hit most of these.

---

## 1. The Peeking Problem (Optional Stopping)

**What happens**: You launch your experiment and check the dashboard daily. At day 4, p = 0.03. You ship the feature.

**Why it's wrong**: You implicitly ran 4 tests (checking on days 1, 2, 3, 4). The probability of getting at least one false positive when checking daily for two weeks is not 5% — it's approximately **30-40%** (Johari et al., 2017).

This is analogous to flipping a coin until you get 5 heads in a row and declaring "this coin is biased toward heads!"

**Quantitative impact**: Johari et al. (2017) showed that if you peek continuously and stop when p < 0.05, your actual false positive rate inflates to ~26% under a realistic peeking schedule.

**Solutions**:
- Pre-commit to a fixed sample size and only look once
- Use sequential testing methods (SPRT, Always Valid Inference)
- Use alpha spending functions if you need planned interim looks

---

## 2. Underpowered Experiments

**What happens**: You run an experiment for 3 days, find p = 0.08, declare "no effect" and move on.

**Why it's wrong**: A study with 50% power has a coin-flip chance of detecting a real effect. If you run 20 such tests and 10 have real effects, you'd detect roughly 5 of them. You're discarding 5 real winners as "not significant."

**Worse**: Underpowered significant results tend to overestimate effect sizes (Type M error, Gelman & Carlin, 2014). If your study only had 30% power to detect the true effect of 2%, you'd need to observe a 5%+ effect to achieve significance — so all your "wins" look bigger than they really are.

**Solution**: Calculate power before launching. Never run without knowing your power at the expected effect size.

---

## 3. P-Hacking and Researcher Degrees of Freedom

**What happens**: The result isn't significant after 2 weeks. So you:
- Try a different metric
- Exclude "outliers"
- Segment by device type until you find a significant subgroup
- Add a covariate to the model

Each of these increases your false positive rate without adjusting α.

**How pervasive is this?** Simmons et al. (2011) showed that innocent-looking analytical choices (measure the dependent variable multiple ways, add/remove covariates, collect more data after checking significance) can inflate false positive rates to **60%+**.

**Solution**:
- Pre-register your analysis plan (metric, covariates, subgroups, sample size) before launching
- Treat exploratory subgroup analyses as hypothesis-generating, not confirmatory
- Apply multiple testing corrections when analyzing many subgroups

---

## 4. Simpson's Paradox in Segmented Analysis

**What happens**: Overall, treatment beats control (conversion: 12% vs. 10%). But when you look by device, treatment is worse on mobile and worse on desktop. How?

This happens when the treatment changes the composition of the user mix (e.g., the treatment attracts more mobile users who convert less). The aggregate result is confounded by the covariate.

**Real-world risk**: Analyzing different time periods, user segments, or channels without accounting for compositional changes.

**Solution**: Analyze pre-specified primary metrics on the randomized population. Segment analyses are exploratory only.

---

## 5. Novelty and Primacy Effects

**Novelty effect**: Users are excited by new features and engage more initially. The effect decays as the feature becomes familiar.

**Primacy effect**: Users are habituated to existing interfaces and initially resist change. Engagement recovers as they adapt.

**How to detect**: Plot your metric by day-since-exposure for each group. If the treatment effect is not stable across the experiment window, you have one of these effects.

**Airbnb's experience**: They've documented novelty effects lasting 2-4 weeks for major UI changes. Running experiments for < 2 weeks in these categories produces unreliable results.

**Solution**:
- Run experiments longer (minimum 2 full business cycles)
- Analyze holdout groups over 90-day periods for major features

---

## 6. Cookie-Based Randomization and Churning

**What happens**: You randomize by cookie. 15-30% of users clear cookies or use multiple devices. A user assigned to control who clears their cookie gets re-randomized and may now see treatment.

**Impact**: Cookie churn of 20% means ~10% of your users see both variants — you've contaminated your control group and diluted the treatment effect. This biases your estimate toward zero.

**Better approaches**:
1. **Authenticated randomization**: Randomize by logged-in user ID. Requires login, but consistent across devices and cookie clears.
2. **Device-level randomization with ID stitching**: Stitch device IDs to user IDs where possible.

---

## 7. Misinterpreting "No Significant Effect" as "No Effect"

**What happens**: p = 0.23, experiment ends. Team concludes "feature has no impact." Feature ships anyway because "it can't hurt."

**Why it's wrong**: Absence of evidence is not evidence of absence. At 80% power, you have a 20% chance of missing a real effect. At 50% power (underpowered experiment), you have a coin-flip.

**Correct framing**: A non-significant result means "we don't have enough evidence to detect an effect at this sample size." It does NOT mean the effect is zero.

**Solution**: Report confidence intervals, not just p-values. "We found no significant effect (95% CI: -1.2% to +3.4%)" is far more informative than "p = 0.23."

---

## 8. Long-Run Metrics vs. Short-Run Proxies

**What happens**: A feature improves 7-day engagement by 15%. It ships. 90-day retention drops by 5%. Product never connects the dots.

**The problem**: Your experiment window is 2 weeks. Your real business KPI is annual revenue. You optimize short-run proxies and may move the metric while hurting the thing you care about.

**Netflix's approach**: They maintain a library of validated surrogates — metrics that have been shown to correlate with long-run retention in controlled holdout studies. They only use surrogates with this validation.

**Solution**:
1. Invest in long-run holdout studies to validate your proxy metrics
2. Always monitor lagged metrics after shipping major features
3. Build dashboards that connect experimental results to business outcomes

---

## References

- Johari, R., Pekelis, L., & Walsh, D. (2017). Always Valid Inference: Bringing Sequential Analysis to A/B Testing. *arXiv:1512.04922*.
- Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-Positive Psychology: Undisclosed Flexibility in Data Collection and Analysis Allows Presenting Anything as Significant. *Psychological Science*.
- Gelman, A., & Carlin, J. (2014). Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors. *Perspectives on Psychological Science*.
- Kohavi, R., & Longbotham, R. (2017). Online Controlled Experiments and A/B Testing. *Encyclopedia of Machine Learning and Data Mining*.
