from pathlib import Path
import seaborn as sns
import streamlit as st
from src.saas_charts import (
    plot_cohort_churn_heatmap,
    plot_monthly_mrr_trend,
    plot_mrr_by_tier_box,
    plot_region_mrr_bar,
    plot_tier_scenario_risk,
    plot_utilization_vs_nps,
)
from src.saas_metrics import (
    build_account_watchlist,
    build_cohort_churn_matrix,
    build_monthly_mrr_bridge,
    build_tier_summary,
    summarize_saas_kpis,
)
from src.saas_prep import (
    audit_and_merge_saas,
    clean_and_engineer_saas,
    load_saas_raw,
    prepare_saas_sources,
)

st.set_page_config(page_title="SaaS Revenue, Cohort & Churn Risk Workbench", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def get_saas_data():
    base_dir = Path(__file__).resolve().parent
    paths = prepare_saas_sources(base_dir / "data", seed=606)
    acc_raw, usg_raw, shocks = load_saas_raw(paths)
    merged, audit = audit_and_merge_saas(acc_raw, usg_raw)
    clean_df, audit = clean_and_engineer_saas(merged, shocks, audit)
    return clean_df, shocks, audit


df, shocks, audit = get_saas_data()

st.title("SaaS Subscription Revenue, Cohort Retention, Churn & Expansion Risk Workbench")
st.caption("B2B SaaS Revenue & Retention Analytics • Multi-Source Data (CSV + SQLite + JSON)")

st.sidebar.header("Portfolio & Scenario Controls")
tiers = ["Starter", "Growth", "Scale", "Enterprise"]
regions = sorted(df["region"].unique())
scenario_names = [sc["scenario_name"] for sc in shocks]

sel_tiers = st.sidebar.multiselect("Plan Tier", tiers, default=tiers)
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)
active_scenario = st.sidebar.selectbox("Stress Scenario", scenario_names, index=0)
min_tickets = st.sidebar.slider("Watchlist Min 6-Mo Support Tickets", min_value=0, max_value=25, value=0, step=1)
only_at_risk = st.sidebar.checkbox("Only At-Risk Flagged Accounts", value=False)

sub = df[df["plan_tier"].isin(sel_tiers) & df["region"].isin(sel_regions)]
if only_at_risk:
    sub = sub[sub["at_risk_flag"] == 1]

if sub.empty:
    st.warning("No SaaS records match the selected filters.")
    st.stop()

kpis = summarize_saas_kpis(sub, shocks, active_scenario)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total MRR", f"${kpis['total_mrr']:,.0f}")
c2.metric("Net Retention (NRR)", f"{kpis['nrr_pct']:.1f}%")
c3.metric("Churn Rate", f"{kpis['churn_rate_pct']:.2f}%")
c4.metric("At-Risk Share", f"{kpis['at_risk_rate_pct']:.2f}%")
c5.metric(f"Risk MRR ({active_scenario})", f"${kpis['active_scenario_risk_mrr']:,.0f}")

tab_ov, tab_vis, tab_tbl, tab_code = st.tabs([
    "Overview",
    "Visual Analytics (6 Charts)",
    "Revenue Tables & Audit",
    "Source Code",
])

with tab_ov:
    st.subheader("Problem")
    st.write(
        "SaaS revenue health depends on more than headline MRR—expansion, contraction, churn, seat utilization, "
        "NPS, and support friction shift across cohorts and tiers while data lives across separate CRM/billing, "
        "usage telemetry, and macro shock sources."
    )
    st.subheader("Solution")
    st.write(
        "This workbench unifies account master CSV data, SQLite monthly usage/billing logs, and JSON churn shock "
        "models, engineers MRR movement and retention features, and provides interactive scenario and risk controls."
    )
    st.subheader("Process")
    st.markdown(
        "- **1. Multi-Source Load & Audit (`src/saas_prep.py`):** Load account CSV, SQLite monthly billing/usage records, and JSON shock models; audit duplicates, negative seats/MRR, and missing NPS/MRR; deduplicate accounts before merging.\n"
        "- **2. Clean & Engineer SaaS Metrics:** Sanitize invalid values, impute missing fields, compute MRR deltas (`expansion_mrr`, `contraction_mrr`, `churned_mrr`), seat utilization, 3-month rolling usage/tickets, Z-scores, and scenario risk MRR.\n"
        "- **3. Visualize, Rank & Audit:** Inspect 6 visual charts, cohort churn heatmaps, tier/scenario summaries, account watchlists, audit JSON, and source code."
    )

with tab_vis:
    trend_df = build_monthly_mrr_bridge(sub)
    tier_df = build_tier_summary(sub, shocks)
    cohort_piv = build_cohort_churn_matrix(sub)

    r1_l, r1_r = st.columns(2)
    with r1_l:
        fig, _ = plot_monthly_mrr_trend(trend_df)
        st.pyplot(fig)
    with r1_r:
        fig, _ = plot_tier_scenario_risk(tier_df, shocks)
        st.pyplot(fig)

    r2_l, r2_r = st.columns(2)
    with r2_l:
        fig, _ = plot_cohort_churn_heatmap(cohort_piv)
        st.pyplot(fig)
    with r2_r:
        fig, _ = plot_mrr_by_tier_box(sub)
        st.pyplot(fig)

    r3_l, r3_r = st.columns(2)
    with r3_l:
        fig, _ = plot_utilization_vs_nps(sub)
        st.pyplot(fig)
    with r3_r:
        fig, _ = plot_region_mrr_bar(sub)
        st.pyplot(fig)

with tab_tbl:
    st.subheader("Plan Tier Risk & Scenario Summary")
    st.dataframe(build_tier_summary(sub, shocks), use_container_width=True)

    st.subheader("Cohort x Plan Tier Churn Matrix")
    st.dataframe(build_cohort_churn_matrix(sub), use_container_width=True)

    st.subheader("Account Churn & Support Watchlist")
    st.dataframe(build_account_watchlist(sub, min_tickets=min_tickets), use_container_width=True)

    st.subheader("Data Quality Audit")
    st.json(audit)

with tab_code:
    selected_mod = st.selectbox(
        "Inspect module",
        ["src/saas_prep.py", "src/saas_metrics.py", "src/saas_charts.py"],
    )
    mod_path = Path(__file__).resolve().parent / selected_mod
    st.code(mod_path.read_text(encoding="utf-8"), language="python")