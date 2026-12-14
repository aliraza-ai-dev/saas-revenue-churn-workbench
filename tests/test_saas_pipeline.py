from pathlib import Path
from src.saas_metrics import summarize_saas_kpis
from src.saas_prep import (
    audit_and_merge_saas,
    clean_and_engineer_saas,
    load_saas_raw,
    prepare_saas_sources,
)


def test_saas_pipeline_end_to_end(tmp_path: Path):
    paths = prepare_saas_sources(tmp_path, seed=606)
    acc_raw, usg_raw, shocks = load_saas_raw(paths)
    merged, audit = audit_and_merge_saas(acc_raw, usg_raw)
    clean_df, audit = clean_and_engineer_saas(merged, shocks, audit)

    assert len(clean_df) > 0
    assert audit["remaining_nans"] == 0
    assert (clean_df["mrr_usd"] >= 0).all()
    assert (clean_df["active_seats"] >= 0).all()

    kpis = summarize_saas_kpis(clean_df, shocks, "Baseline")
    assert kpis["unique_accounts"] == 180