import numpy as np
import pandas as pd


def _scenario_col(scenario_name: str) -> str:
    return "at_risk_mrr_" + scenario_name.lower().replace(" ", "_").replace("+", "and")


def summarize_saas_kpis(df: pd.DataFrame, shocks: list[dict], active_scenario: str) -> dict:
    """Compute core SaaS revenue, retention, churn, utilization, and scenario risk KPIs."""
    total_mrr = float(df["mrr_usd"].sum())
    prev_mrr = float(df["prev_mrr"].sum())
    exp_mrr = float(df["expansion_mrr"].sum())
    con_mrr = float(df["contraction_mrr"].sum())
    ch_mrr = float(df["churned_mrr"].sum())

    nrr_pct = ((prev_mrr + exp_mrr - con_mrr - ch_mrr) / prev_mrr * 100.0) if prev_mrr > 0 else 100.0
    sc_col = _scenario_col(active_scenario)
    active_risk_mrr = float(df[sc_col].sum()) if sc_col in df.columns else 0.0

    return {
        "rows": int(len(df)),
        "unique_accounts": int(df["account_id"].nunique()),
        "total_mrr": round(total_mrr, 2),
        "nrr_pct": round(nrr_pct, 2),
        "churn_rate_pct": round(float(df["churned_flag"].mean() * 100.0), 2),
        "at_risk_rate_pct": round(float(df["at_risk_flag"].mean() * 100.0), 2),
        "median_utilization_pct": round(float(df["seat_utilization"].median() * 100.0), 1),
        "active_scenario_risk_mrr": round(active_risk_mrr, 2),
    }


def build_monthly_mrr_bridge(df: pd.DataFrame) -> pd.DataFrame:
    """Build monthly MRR, expansion, contraction, churned MRR, and rolling API usage trend."""
    return (
        df.groupby("billing_month", as_index=False)
        .agg(
            total_mrr=("mrr_usd", "sum"),
            expansion_mrr=("expansion_mrr", "sum"),
            contraction_mrr=("contraction_mrr", "sum"),
            churned_mrr=("churned_mrr", "sum"),
            avg_3m_api_k=("api_3m_avg", "mean"),
            churn_rate=("churned_flag", "mean"),
        )
        .sort_values("billing_month")
        .reset_index(drop=True)
        .round({
            "total_mrr": 2,
            "expansion_mrr": 2,
            "contraction_mrr": 2,
            "churned_mrr": 2,
            "avg_3m_api_k": 1,
            "churn_rate": 4,
        })
    )


def build_tier_summary(df: pd.DataFrame, shocks: list[dict]) -> pd.DataFrame:
    """Summarize MRR, seat utilization, NPS, churn rate, and shock risk across plan tiers."""
    summary = (
        df.groupby("plan_tier", as_index=False)
        .agg(
            accounts=("account_id", "nunique"),
            total_mrr=("mrr_usd", "sum"),
            avg_nps=("nps_score", "mean"),
            median_utilization=("seat_utilization", "median"),
            churn_rate=("churned_flag", "mean"),
            at_risk_rate=("at_risk_flag", "mean"),
        )
        .sort_values("total_mrr", ascending=False)
        .reset_index(drop=True)
    )

    for sc in shocks:
        col = _scenario_col(sc["scenario_name"])
        if col in df.columns:
            sc_df = df.groupby("plan_tier", as_index=False)[col].sum()
            summary = summary.merge(sc_df, on="plan_tier", how="left")

    return summary.round({
        "total_mrr": 2,
        "avg_nps": 1,
        "median_utilization": 3,
        "churn_rate": 4,
        "at_risk_rate": 4,
    })


def build_cohort_churn_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot 30-day/period churn rate by signup cohort_month (rows) and plan_tier (columns)."""
    piv = pd.pivot_table(
        df,
        values="churned_flag",
        index="cohort_month",
        columns="plan_tier",
        aggfunc="mean",
        fill_value=0.0,
    )
    return piv.tail(8).round(3)


def build_account_watchlist(df: pd.DataFrame, min_tickets: int = 0) -> pd.DataFrame:
    """Rank accounts by churn probability/flag, support tickets, and MRR exposure."""
    w = (
        df.groupby(["account_id", "plan_tier", "region"], as_index=False)
        .agg(
            avg_mrr=("mrr_usd", "mean"),
            z_mrr=("z_mrr", "mean"),
            avg_nps=("nps_score", "mean"),
            median_util=("seat_utilization", "median"),
            total_tickets=("support_tickets", "sum"),
            churn_events=("churned_flag", "sum"),
        )
    )
    if min_tickets > 0:
        w = w[w["total_tickets"] >= min_tickets]
    return (
        w.sort_values(["churn_events", "total_tickets", "avg_mrr"], ascending=[False, False, False])
        .reset_index(drop=True)
        .round({"avg_mrr": 2, "z_mrr": 2, "avg_nps": 1, "median_util": 3})
    )