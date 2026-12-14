from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd


def prepare_saas_sources(data_dir: Path, seed: int = 606) -> dict[str, Path]:
    """Generate realistic multi-source B2B SaaS datasets (CSV, SQLite, JSON) with messy edge cases."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    csv_path = data_dir / "accounts_master.csv"
    db_path = data_dir / "monthly_billing_usage.db"
    json_path = data_dir / "macro_churn_shocks.json"

    n_accounts = 180
    tiers = ["Starter", "Growth", "Scale", "Enterprise"]
    tier_prices = {"Starter": 35.0, "Growth": 75.0, "Scale": 140.0, "Enterprise": 240.0}

    chosen_tiers = rng.choice(tiers, size=n_accounts, p=[0.30, 0.32, 0.23, 0.15])
    base_seats = np.array([
        int(rng.integers(5, 25)) if t == "Starter"
        else int(rng.integers(15, 60)) if t == "Growth"
        else int(rng.integers(40, 140)) if t == "Scale"
        else int(rng.integers(100, 350))
        for t in chosen_tiers
    ])
    unit_prices = np.array([tier_prices[t] for t in chosen_tiers])

    accounts = pd.DataFrame({
        "account_id": [f"ACC-{i:04d}" for i in range(1, n_accounts + 1)],
        "signup_date": rng.choice(pd.date_range("2025-01-01", "2026-04-01", freq="D"), size=n_accounts),
        "plan_tier": chosen_tiers,
        "region": rng.choice(["North America", "Europe", "APAC", "MENA"], size=n_accounts, p=[0.38, 0.27, 0.20, 0.15]),
        "contract_term_months": rng.choice([1, 12, 24], size=n_accounts, p=[0.35, 0.45, 0.20]),
        "base_seats": base_seats,
        "unit_seat_price": unit_prices,
        "nps_score": np.round(rng.normal(loc=36.0, scale=22.0, size=n_accounts), 1),
    })

    # Inject realistic messy rows in accounts
    accounts.loc[rng.choice(n_accounts, size=14, replace=False), "nps_score"] = np.nan
    accounts.loc[rng.choice(n_accounts, size=5, replace=False), "base_seats"] = -10
    accounts = pd.concat([accounts, accounts.iloc[[0, 12, 45, 90]]], ignore_index=True)
    accounts.to_csv(csv_path, index=False)

    months = ["2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01"]
    rows = []
    for _, acc in accounts.drop_duplicates("account_id").iterrows():
        seats = max(3, int(abs(acc["base_seats"])))
        rate = float(acc["unit_seat_price"])
        api_base = float(rng.uniform(25.0, 450.0))
        for m_idx, m_str in enumerate(months):
            active_s = max(0, int(rng.normal(seats * 0.86, seats * 0.12)))
            if rng.random() < 0.025:
                active_s = -4  # messy negative seat count
            api_k = round(max(1.0, float(rng.normal(api_base * (1 + 0.04 * m_idx), api_base * 0.22))), 1)
            tickets = int(rng.poisson(lam=2.5 if acc["plan_tier"] in ["Scale", "Enterprise"] else 1.4))
            mrr = round(max(0.0, active_s * rate * (1.0 + rng.normal(0.0, 0.05))), 2)
            if rng.random() < 0.03:
                mrr = np.nan  # missing MRR snapshot
            if rng.random() < 0.015:
                mrr = -250.0  # negative MRR entry
            churn_prob = 0.14 if (pd.isna(acc["nps_score"]) or acc["nps_score"] < 10) else 0.04
            churned = int(rng.random() < churn_prob)
            rows.append((acc["account_id"], m_str, active_s, api_k, tickets, mrr, churned))

    usage_df = pd.DataFrame(
        rows,
        columns=["account_id", "billing_month", "active_seats", "api_calls_k", "support_tickets", "mrr_usd", "churned_flag"],
    )
    usage_df = pd.concat([usage_df, usage_df.iloc[[2, 17, 64, 120]]], ignore_index=True)

    with sqlite3.connect(db_path) as conn:
        usage_df.to_sql("monthly_billing_usage", conn, if_exists="replace", index=False)

    shocks = [
        {"scenario_name": "Baseline", "churn_add": 0.00, "seat_mult": 1.00},
        {"scenario_name": "Budget Freeze", "churn_add": 0.05, "seat_mult": 0.90},
        {"scenario_name": "Downturn + Seat Cut", "churn_add": 0.12, "seat_mult": 0.78},
    ]
    json_path.write_text(json.dumps(shocks, indent=2), encoding="utf-8")

    return {"csv": csv_path, "db": db_path, "json": json_path}


def load_saas_raw(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Load CSV account master, SQLite monthly billing/usage table, and JSON shock scenarios."""
    accounts_raw = pd.read_csv(paths["csv"])
    with sqlite3.connect(paths["db"]) as conn:
        usage_raw = pd.read_sql("SELECT * FROM monthly_billing_usage", conn)
    shocks = json.loads(paths["json"].read_text(encoding="utf-8"))
    return accounts_raw, usage_raw, shocks


def audit_and_merge_saas(accounts_raw: pd.DataFrame, usage_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Audit raw data quality issues across sources and merge monthly usage with account master."""
    audit = {
        "accounts_raw_rows": int(len(accounts_raw)),
        "usage_raw_rows": int(len(usage_raw)),
        "account_duplicates": int(accounts_raw.duplicated().sum()),
        "usage_duplicates": int(usage_raw.duplicated().sum()),
        "invalid_base_seats": int((accounts_raw["base_seats"] <= 0).sum()),
        "missing_nps_score": int(accounts_raw["nps_score"].isna().sum()),
        "negative_active_seats": int((usage_raw["active_seats"] < 0).sum()),
        "missing_mrr_usd": int(usage_raw["mrr_usd"].isna().sum()),
        "negative_mrr_usd": int((usage_raw["mrr_usd"] < 0).sum()),
    }

    acc_clean = accounts_raw.drop_duplicates(subset=["account_id"], keep="first").copy()
    usg_clean = usage_raw.drop_duplicates().copy()

    merged = pd.merge(usg_clean, acc_clean, on="account_id", how="left")
    audit["merged_rows"] = int(len(merged))
    return merged, audit


def clean_and_engineer_saas(
    merged_df: pd.DataFrame,
    shocks: list[dict],
    audit: dict,
) -> tuple[pd.DataFrame, dict]:
    """Clean invalid/missing values and engineer MRR movement, utilization, rolling & shock metrics."""
    df = (
        merged_df.assign(
            signup_date=lambda d: pd.to_datetime(d["signup_date"]),
            billing_month=lambda d: pd.to_datetime(d["billing_month"]),
            base_seats=lambda d: d["base_seats"].where(d["base_seats"] > 0, np.nan),
            active_seats=lambda d: d["active_seats"].where(d["active_seats"] >= 0, np.nan),
            mrr_usd=lambda d: d["mrr_usd"].where(d["mrr_usd"] >= 0, np.nan),
            nps_score=lambda d: d["nps_score"].clip(lower=-100.0, upper=100.0),
        )
        .sort_values(["account_id", "billing_month"])
        .reset_index(drop=True)
    )

    df["base_seats"] = (
        df["base_seats"]
        .fillna(df.groupby("plan_tier")["base_seats"].transform("median"))
        .fillna(20.0)
        .round(0)
    )
    df["nps_score"] = (
        df["nps_score"]
        .fillna(df.groupby("plan_tier")["nps_score"].transform("median"))
        .fillna(35.0)
        .round(1)
    )
    df["active_seats"] = (
        df["active_seats"]
        .fillna(df.groupby("account_id")["active_seats"].transform("median"))
        .fillna(df["base_seats"] * 0.85)
        .round(0)
    )
    df["mrr_usd"] = (
        df["mrr_usd"]
        .fillna(df["active_seats"] * df["unit_seat_price"])
        .round(2)
    )

    g = df.groupby("account_id")
    df["prev_mrr"] = g["mrr_usd"].shift(1).fillna(df["mrr_usd"]).round(2)
    df["mrr_delta"] = (df["mrr_usd"] - df["prev_mrr"]).round(2)
    df["expansion_mrr"] = np.where((df["churned_flag"] == 0) & (df["mrr_delta"] > 0), df["mrr_delta"], 0.0).round(2)
    df["contraction_mrr"] = np.where((df["churned_flag"] == 0) & (df["mrr_delta"] < 0), df["mrr_delta"].abs(), 0.0).round(2)
    df["churned_mrr"] = np.where(df["churned_flag"] == 1, df["prev_mrr"], 0.0).round(2)

    df["api_3m_avg"] = g["api_calls_k"].transform(lambda s: s.rolling(3, min_periods=1).mean()).round(1)
    df["tickets_3m_sum"] = g["support_tickets"].transform(lambda s: s.rolling(3, min_periods=1).sum()).round(0)

    mrr_mean = df["mrr_usd"].mean()
    mrr_std = df["mrr_usd"].std() if df["mrr_usd"].std() > 0 else 1.0

    df = df.assign(
        cohort_month=lambda d: d["signup_date"].dt.to_period("M").astype(str),
        seat_utilization=lambda d: np.where(
            d["base_seats"] > 0,
            (d["active_seats"] / d["base_seats"]).clip(0.0, 2.0),
            0.0,
        ).round(3),
        z_mrr=lambda d: ((d["mrr_usd"] - mrr_mean) / mrr_std).round(2),
    )

    df["at_risk_flag"] = (
        (df["nps_score"] < 15.0)
        | (df["support_tickets"] >= 4)
        | (df["seat_utilization"] < 0.55)
    ).astype(int)

    for sc in shocks:
        col_name = "at_risk_mrr_" + sc["scenario_name"].lower().replace(" ", "_").replace("+", "and")
        effective_mrr = df["mrr_usd"] * sc["seat_mult"]
        risk_weight = np.clip(0.15 + sc["churn_add"] + np.where(df["at_risk_flag"] == 1, 0.25, 0.0), 0.0, 1.0)
        df[col_name] = (effective_mrr * risk_weight).round(2)

    audit["clean_rows"] = int(len(df))
    audit["remaining_nans"] = int(df.isna().sum().sum())
    return df, audit