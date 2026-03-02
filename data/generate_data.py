"""
Synthetic Data Generator for A/B Testing Examples
===================================================
Generates realistic datasets for four tech company use cases:
1. E-commerce: CTR and conversion rate experiment
2. SaaS: Feature impact on 30-day retention
3. Social Feed: Engagement rate with algorithmic ranking change
4. Pricing Page: Layout impact on booking conversion

All datasets include pre-experiment covariates (for CUPED),
user-level features, and realistic noise distributions.

Usage:
    python data/generate_data.py

Outputs all CSV files to the data/ directory.
"""

import numpy as np
import pandas as pd
import os

# Reproducibility
SEED = 42
rng = np.random.default_rng(SEED)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────────────────────────
# Dataset 1: E-commerce CTR / Conversion Experiment
# Scenario: A tech retailer (think Shopify merchant) tests a new
#           product page layout. Primary metric: conversion rate.
#           Secondary: revenue per session.
# ─────────────────────────────────────────────────────────────────

def generate_ecommerce(n=10000):
    """
    Simulate an e-commerce A/B test.
    - Control: old product page (conversion ~4.5%)
    - Treatment: new layout with social proof + scarcity signals (+18% relative lift)
    - Realistic: right-skewed revenue, user-level heterogeneity
    """
    user_ids = np.arange(1, n + 1)

    # Randomize 50/50
    treatment = rng.choice([0, 1], size=n)

    # User features
    device = rng.choice(['mobile', 'desktop', 'tablet'], size=n, p=[0.58, 0.35, 0.07])
    account_age_days = rng.integers(1, 1500, size=n)
    is_returning = (account_age_days > 30).astype(int)

    # Pre-experiment conversion rate (for CUPED)
    # Users with more history tend to convert more consistently
    pre_exp_baseline = 0.04 + 0.02 * is_returning + 0.01 * (device == 'desktop')
    pre_exp_conversions = rng.binomial(1, np.clip(pre_exp_baseline, 0, 1))
    pre_exp_revenue = pre_exp_conversions * rng.lognormal(mean=3.5, sigma=1.2, size=n)

    # Experiment-period conversion
    # True effect: +18% relative lift (4.5% → 5.31%)
    baseline_conversion = (
        0.035
        + 0.015 * (device == 'desktop')
        + 0.010 * is_returning
        + 0.005 * (device == 'tablet')
    )
    treatment_effect = 0.008  # absolute lift in treatment

    final_rate = baseline_conversion + treatment_effect * treatment
    converted = rng.binomial(1, np.clip(final_rate, 0, 1))

    # Revenue: lognormal, treatment also increases order value slightly
    # Log-normal: mean=$48, some high-value orders
    log_mean = 3.7 + 0.10 * treatment + 0.15 * (device == 'desktop')
    revenue = converted * rng.lognormal(mean=log_mean, sigma=1.1, size=n)

    # Session duration (seconds): treatment reduces bounce
    session_duration = rng.lognormal(
        mean=5.0 + 0.3 * treatment + 0.2 * is_returning,
        sigma=0.8,
        size=n
    )

    df = pd.DataFrame({
        'user_id': user_ids,
        'treatment': treatment,
        'device': device,
        'account_age_days': account_age_days,
        'is_returning_customer': is_returning,
        'pre_exp_converted': pre_exp_conversions,
        'pre_exp_revenue': pre_exp_revenue.round(2),
        'converted': converted,
        'revenue': revenue.round(2),
        'session_duration_sec': session_duration.round(1),
    })

    # Add some realistic missingness (5% of session durations)
    missing_idx = rng.choice(n, size=int(0.05 * n), replace=False)
    df.loc[missing_idx, 'session_duration_sec'] = np.nan

    out_path = os.path.join(OUTPUT_DIR, 'ecommerce_experiment.csv')
    df.to_csv(out_path, index=False)
    print(f"[1/4] E-commerce data: {n:,} users → {out_path}")

    # Print summary
    for grp, name in [(0, 'Control'), (1, 'Treatment')]:
        mask = df['treatment'] == grp
        cr = df.loc[mask, 'converted'].mean()
        rev = df.loc[mask, 'revenue'].mean()
        print(f"       {name}: n={mask.sum():,}, CVR={cr:.3%}, AvgRevenue=${rev:.2f}")

    return df


# ─────────────────────────────────────────────────────────────────
# Dataset 2: SaaS Feature — 30-day Retention
# Scenario: A B2B SaaS company (think Slack/Notion) tests a new
#           onboarding flow. Primary metric: 30-day retention.
#           Secondary: feature adoption, support tickets.
# ─────────────────────────────────────────────────────────────────

def generate_saas_retention(n=5000):
    """
    Simulate a SaaS onboarding A/B test.
    - Control: old onboarding (30-day retention ~65%)
    - Treatment: guided onboarding (+8pp absolute lift to 73%)
    - Realistic: plan tier heterogeneity, company size effects
    """
    user_ids = np.arange(1, n + 1)
    treatment = rng.choice([0, 1], size=n)

    plan = rng.choice(['free', 'starter', 'professional', 'enterprise'],
                      size=n, p=[0.45, 0.30, 0.15, 0.10])
    company_size = rng.choice(['solo', 'small', 'mid', 'large'],
                               size=n, p=[0.30, 0.35, 0.25, 0.10])

    # Pre-experiment: 7-day retention (proxy for engagement)
    pre_7day = rng.binomial(1, p=np.where(plan == 'free', 0.50,
                              np.where(plan == 'starter', 0.70,
                              np.where(plan == 'professional', 0.82, 0.91))))

    # 30-day retention probability
    base_retention = (
        0.50 * (plan == 'free')
        + 0.68 * (plan == 'starter')
        + 0.80 * (plan == 'professional')
        + 0.92 * (plan == 'enterprise')
    )

    treatment_lift = (
        0.10 * (plan == 'free')   # biggest lift for free users (more to gain)
        + 0.08 * (plan == 'starter')
        + 0.05 * (plan == 'professional')
        + 0.02 * (plan == 'enterprise')  # enterprise already retained by CSM
    ) * treatment

    retained_30d = rng.binomial(1, np.clip(base_retention + treatment_lift, 0, 1))

    # Feature adoption: treatment increases feature discovery
    features_used = rng.poisson(
        lam=np.clip(2.0 + 2.5 * treatment + 1.5 * (plan != 'free') +
                    0.5 * (company_size == 'large'), 0.5, 15)
    )

    # Support tickets: treatment reduces confusion
    support_tickets = rng.poisson(
        lam=np.clip(1.5 - 0.5 * treatment + 1.0 * (plan == 'free'), 0.1, 10)
    )

    # Days to key action (set up first integration)
    days_to_setup = rng.exponential(
        scale=np.clip(7 - 3 * treatment - 2 * (plan == 'enterprise'), 1, 30)
    )
    days_to_setup = np.clip(days_to_setup, 1, 30).round(1)

    df = pd.DataFrame({
        'user_id': user_ids,
        'treatment': treatment,
        'plan': plan,
        'company_size': company_size,
        'pre_7day_retention': pre_7day,
        'retained_30day': retained_30d,
        'features_used': features_used,
        'support_tickets': support_tickets,
        'days_to_first_setup': days_to_setup,
    })

    out_path = os.path.join(OUTPUT_DIR, 'saas_retention.csv')
    df.to_csv(out_path, index=False)
    print(f"[2/4] SaaS retention data: {n:,} users → {out_path}")

    for grp, name in [(0, 'Control'), (1, 'Treatment')]:
        mask = df['treatment'] == grp
        ret = df.loc[mask, 'retained_30day'].mean()
        print(f"       {name}: n={mask.sum():,}, 30d-Retention={ret:.3%}")

    return df


# ─────────────────────────────────────────────────────────────────
# Dataset 3: Social Feed Algorithm Experiment
# Scenario: LinkedIn-style platform tests a new ranking model.
#           Primary: weekly active days. Secondary: post engagement.
#           COMPLICATION: network effects simulation.
# ─────────────────────────────────────────────────────────────────

def generate_feed_ranking(n=20000):
    """
    Simulate a social feed algorithm experiment with network effects.
    Includes both user-level and cluster-level randomization for comparison.
    """
    user_ids = np.arange(1, n + 1)

    # Cluster assignment (ego-clusters of size ~15)
    n_clusters = n // 15
    cluster_id = rng.integers(0, n_clusters, size=n)

    # Cluster-level treatment (proper approach)
    cluster_treatment = rng.choice([0, 1], size=n_clusters)
    cluster_assigned_treatment = cluster_treatment[cluster_id]

    # Individual-level treatment (naive approach — contaminated)
    individual_treatment = rng.choice([0, 1], size=n)

    # User features
    follower_count = rng.lognormal(mean=3.5, sigma=1.5, size=n).astype(int)
    follower_count = np.clip(follower_count, 5, 10000)
    is_content_creator = (rng.uniform(size=n) < 0.15).astype(int)

    # Pre-experiment: weekly active days (0-7)
    pre_wad = rng.integers(0, 8, size=n)

    # True treatment effect: +0.4 days/week active (moderate)
    base_wad = 3.0 + 0.5 * is_content_creator + 0.001 * np.log1p(follower_count)

    # With cluster randomization (correct)
    wad_cluster = rng.poisson(
        np.clip(base_wad + 0.4 * cluster_assigned_treatment, 0.1, 7)
    )
    wad_cluster = np.clip(wad_cluster, 0, 7).astype(float)

    # With individual randomization (inflated due to interference)
    # Treated users create content that control users also see → inflated control
    spillover_to_control = 0.2  # 20% of treatment effect spills to control
    wad_individual = rng.poisson(
        np.clip(
            base_wad
            + 0.4 * individual_treatment  # direct effect
            + 0.4 * spillover_to_control * (1 - individual_treatment),  # spillover
            0.1, 7
        )
    )
    wad_individual = np.clip(wad_individual, 0, 7).astype(float)

    # Post engagement (likes + comments per week)
    post_engagement = rng.poisson(
        np.clip(
            2.0 * is_content_creator
            + 0.5 * cluster_assigned_treatment
            + 0.1 * np.log1p(follower_count),
            0.1, 50
        )
    )

    df = pd.DataFrame({
        'user_id': user_ids,
        'cluster_id': cluster_id,
        'cluster_treatment': cluster_assigned_treatment,
        'individual_treatment': individual_treatment,
        'follower_count': follower_count,
        'is_content_creator': is_content_creator,
        'pre_exp_weekly_active_days': pre_wad,
        'weekly_active_days_cluster_rand': wad_cluster,
        'weekly_active_days_individual_rand': wad_individual,
        'post_engagement': post_engagement,
    })

    out_path = os.path.join(OUTPUT_DIR, 'feed_ranking.csv')
    df.to_csv(out_path, index=False)
    print(f"[3/4] Feed ranking data: {n:,} users → {out_path}")

    # Show the bias from individual randomization
    c_effect_cluster = (df.loc[df.cluster_treatment==1, 'weekly_active_days_cluster_rand'].mean() -
                        df.loc[df.cluster_treatment==0, 'weekly_active_days_cluster_rand'].mean())
    c_effect_indiv = (df.loc[df.individual_treatment==1, 'weekly_active_days_individual_rand'].mean() -
                      df.loc[df.individual_treatment==0, 'weekly_active_days_individual_rand'].mean())
    print(f"       True effect (cluster-rand): +{c_effect_cluster:.3f} days/week")
    print(f"       Biased effect (user-rand):  +{c_effect_indiv:.3f} days/week  ← network interference bias")

    return df


# ─────────────────────────────────────────────────────────────────
# Dataset 4: Pricing Page Layout Experiment
# Scenario: Airbnb/booking-style platform tests pricing transparency.
#           Control: show per-night rate only.
#           Treatment: show total price upfront (including fees).
#           Primary: booking completion rate.
# ─────────────────────────────────────────────────────────────────

def generate_pricing_experiment(n=8000):
    """
    Simulate a pricing transparency experiment.
    Treatment shows total price (including fees) upfront.
    This increases booking for budget-conscious users but
    may decrease for users surprised by fees at checkout.
    """
    user_ids = np.arange(1, n + 1)
    treatment = rng.choice([0, 1], size=n)

    user_type = rng.choice(['budget', 'standard', 'premium'],
                            size=n, p=[0.40, 0.45, 0.15])
    is_mobile = (rng.uniform(size=n) < 0.60).astype(int)
    prior_bookings = rng.integers(0, 20, size=n)

    # Pre-experiment booking rate
    pre_booking = rng.binomial(
        1, p=np.where(user_type == 'budget', 0.08,
                      np.where(user_type == 'standard', 0.12, 0.20))
    )

    # Treatment effect varies by user type
    # Budget users: benefit most from seeing total upfront (fewer checkout surprises)
    # Premium users: slight negative effect (seeing fees is a minor deterrent)
    treatment_effect = (
        0.025 * (user_type == 'budget')
        + 0.010 * (user_type == 'standard')
        - 0.005 * (user_type == 'premium')
    ) * treatment

    base_booking_rate = (
        0.07 * (user_type == 'budget')
        + 0.11 * (user_type == 'standard')
        + 0.19 * (user_type == 'premium')
        + 0.02 * (prior_bookings > 3)
        - 0.01 * is_mobile  # mobile has slightly lower completion
    )

    booked = rng.binomial(1, np.clip(base_booking_rate + treatment_effect, 0, 1))

    # Average daily rate (booking value)
    adr = rng.lognormal(
        mean=4.5 + 0.8 * (user_type == 'premium') + 0.1 * (user_type == 'standard'),
        sigma=0.6,
        size=n
    )
    booking_value = booked * adr

    # Time on pricing page (seconds)
    time_on_page = rng.lognormal(
        mean=3.5 + 0.4 * treatment,  # treatment: users spend more time reviewing
        sigma=0.7,
        size=n
    )

    df = pd.DataFrame({
        'user_id': user_ids,
        'treatment': treatment,
        'user_type': user_type,
        'is_mobile': is_mobile,
        'prior_bookings': prior_bookings,
        'pre_exp_booked': pre_booking,
        'booked': booked,
        'booking_value_usd': booking_value.round(2),
        'time_on_page_sec': time_on_page.round(1),
    })

    out_path = os.path.join(OUTPUT_DIR, 'pricing_experiment.csv')
    df.to_csv(out_path, index=False)
    print(f"[4/4] Pricing experiment data: {n:,} users → {out_path}")

    for grp, name in [(0, 'Control'), (1, 'Treatment')]:
        mask = df['treatment'] == grp
        br = df.loc[mask, 'booked'].mean()
        bv = df.loc[mask, 'booking_value_usd'].mean()
        print(f"       {name}: n={mask.sum():,}, BookingRate={br:.3%}, AvgValue=${bv:.2f}")

    return df


if __name__ == '__main__':
    print("Generating synthetic A/B testing datasets...\n")
    df1 = generate_ecommerce(n=10000)
    print()
    df2 = generate_saas_retention(n=5000)
    print()
    df3 = generate_feed_ranking(n=20000)
    print()
    df4 = generate_pricing_experiment(n=8000)
    print("\nAll datasets generated successfully.")
