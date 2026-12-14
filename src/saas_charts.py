import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_monthly_mrr_trend(trend_df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot monthly total MRR alongside churned MRR."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(
        trend_df["billing_month"].dt.strftime("%Y-%m"),
        trend_df["total_mrr"],
        marker="o",
        linewidth=2.2,
        color="#1D4ED8",
        label="Total MRR ($)",
    )
    ax.bar(
        trend_df["billing_month"].dt.strftime("%Y-%m"),
        trend_df["churned_mrr"],
        alpha=0.45,
        color="#DC2626",
        width=0.45,
        label="Churned MRR ($)",
    )
    ax.set_title("Monthly MRR vs. Churned MRR")
    ax.set_xlabel("Billing Month")
    ax.set_ylabel("USD ($)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    plt.tight_layout()
    return fig, ax


def plot_tier_scenario_risk(tier_df: pd.DataFrame, shocks: list[dict]) -> tuple[plt.Figure, plt.Axes]:
    """Compare at-risk MRR across plan tiers under macro shock scenarios."""
    cols = [
        "at_risk_mrr_" + sc["scenario_name"].lower().replace(" ", "_").replace("+", "and")
        for sc in shocks
    ]
    avail = [c for c in cols if c in tier_df.columns]
    melted = tier_df.melt(id_vars="plan_tier", value_vars=avail, var_name="scenario", value_name="risk_mrr")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.barplot(data=melted, x="plan_tier", y="risk_mrr", hue="scenario", palette="Set2", ax=ax)
    ax.set_title("At-Risk MRR ($) Across Scenarios by Plan Tier")
    ax.set_xlabel("Plan Tier")
    ax.set_ylabel("At-Risk MRR ($)")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    return fig, ax


def plot_cohort_churn_heatmap(cohort_pivot: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot heatmap of churn rates across recent signup cohorts and plan tiers."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.heatmap(cohort_pivot, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.4, ax=ax)
    ax.set_title("Churn Rate Heatmap (Cohort vs. Tier)")
    ax.set_xlabel("Plan Tier")
    ax.set_ylabel("Signup Cohort")
    plt.tight_layout()
    return fig, ax


def plot_mrr_by_tier_box(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Show MRR distribution and outliers across plan tiers."""
    order = ["Starter", "Growth", "Scale", "Enterprise"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.boxplot(
        data=df,
        x="plan_tier",
        y="mrr_usd",
        hue="plan_tier",
        order=order,
        hue_order=order,
        palette="pastel",
        legend=False,
        ax=ax,
    )
    ax.set_title("Account MRR Distribution by Plan Tier")
    ax.set_xlabel("Plan Tier")
    ax.set_ylabel("Monthly Recurring Revenue ($)")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    return fig, ax


def plot_utilization_vs_nps(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot seat utilization against NPS score colored by churn status."""
    sample = df.sample(min(len(df), 400), random_state=606)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.scatterplot(
        data=sample,
        x="seat_utilization",
        y="nps_score",
        hue="churned_flag",
        alpha=0.72,
        palette="coolwarm",
        ax=ax,
    )
    ax.axvline(0.55, color="#D97706", linestyle="--", linewidth=1.2, label="Low Util (0.55)")
    ax.axhline(15.0, color="#DC2626", linestyle=":", linewidth=1.2, label="Low NPS (15)")
    ax.set_title("Seat Utilization vs. NPS Score (Churn)")
    ax.set_xlabel("Seat Utilization Ratio")
    ax.set_ylabel("NPS Score")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig, ax


def plot_region_mrr_bar(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot total MRR by region split by churned status."""
    reg = df.groupby(["region", "churned_flag"], as_index=False)["mrr_usd"].sum()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.barplot(data=reg, x="region", y="mrr_usd", hue="churned_flag", palette="viridis", ax=ax)
    ax.set_title("MRR by Region & Churn Flag")
    ax.set_xlabel("Region")
    ax.set_ylabel("Total MRR ($)")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    return fig, ax