"""Independently check the completed month-end-as-of rolling model exports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
CODE_ROOT = PROJECT if (PROJECT / "dynamic_tweedie_state_space.py").is_file() else ROOT
DATA_ROOT = PROJECT if (PROJECT / "Beijing_area_risk_corrected.xlsx").is_file() else PROJECT / "03_data"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder: Path) -> dict:
    folder = folder.resolve()
    completion = json.loads((folder / "completion.json").read_text(encoding="utf-8"))
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    selected = json.loads((folder / "selected_tree.json").read_text(encoding="utf-8"))
    assert completion["complete"] and completion["trials"] == 24
    assert completion["development_origins"] == list(range(25, 49))
    assert completion["prediction_rows"] == 24 * 170 * 3
    assert config["data_sha256"] == _sha(DATA_ROOT / "Beijing_area_risk_corrected.xlsx")
    assert config["edges_sha256"] == _sha(DATA_ROOT / "street_adjacency_edges.csv")
    assert config["asof_code_sha256"] == _sha(ROOT / "asof_monthly_features.py")
    assert config["base_model_sha256"] == _sha(CODE_ROOT / "dynamic_tweedie_state_space.py")
    assert config["search_code_sha256"] == _sha(CODE_ROOT / "tgb_parameter_search.py")
    trials = pd.read_csv(folder / "optuna_trials.csv")
    assert len(trials) == 24 and trials.number.nunique() == 24
    assert trials.state.eq("COMPLETE").all()
    assert selected["trial_id"] == completion["selected_trial"]
    assert selected["state_stage"] == completion["selected_stage"]

    p = pd.read_csv(folder / "development_parameters.csv")
    d = pd.read_csv(folder / "development_predictions.csv")
    w = pd.read_csv(folder / "weekly_metrics.csv")
    m = pd.read_csv(folder / "mean_weekly_metrics.csv")
    models = {"A-S0", "A-S1", "A-S2"}
    assert len(p) == 72 and len(d) == 12240 and len(w) == 72 and len(m) == 3
    for frame in (p, d, w):
        assert set(frame.model_name) == models
        assert set(frame.origin if "origin" in frame else frame.week) == set(range(25, 49))
    assert p.groupby(["origin", "model_name"]).size().eq(1).all()
    assert d.groupby(["week", "model_name"]).size().eq(170).all()
    assert p.loc[p.model_name.eq("A-S0"), "q"].eq(0).all()
    assert p.loc[p.model_name.eq("A-S1"), "rho"].eq(0).all()
    s2_params = p.loc[p.model_name.eq("A-S2")]
    assert len(s2_params) == 24
    assert s2_params.rho.eq(.95).all() and s2_params.q.eq(.02).all()
    assert len(list((folder / "models").glob("origin_*_A.txt"))) == 24

    eps = 1e-9
    assert np.max(np.abs(d.risk_true - d.count_true / d.area)) < eps
    assert np.max(np.abs(d.risk_pred - d.count_pred / d.area)) < eps
    assert np.max(np.abs(d.calibrated_base_risk - d.base_prediction *
                         np.exp(d.merge(p[["origin", "model_name", "a"]],
                                        left_on=["week", "model_name"],
                                        right_on=["origin", "model_name"],
                                        validate="many_to_one").a.to_numpy()))) < eps
    assert np.max(np.abs(d.risk_pred - d.calibrated_base_risk *
                         np.exp(d.prior_m + .5 * d.prior_P))) < eps
    assert d.zero_probability.between(0, 1).all()
    assert d.high_risk_probability.between(0, 1).all()
    assert (d.interval_low_count <= d.interval_high_count).all()
    for name in models:
        part = w.loc[w.model_name.eq(name)]
        row = m.loc[m.model_name.eq(name)].iloc[0]
        for col in ("mean_log_score", "MAE_density", "RMSE_density", "AP_high_risk",
                    "high_risk_brier", "interval_coverage", "interval_width_density"):
            assert abs(part[col].mean() - row[col]) < eps, (name, col)

    # Reconstruct fixed-budget screening directly from the street-week exports.
    hits = {}
    better_log_weeks = 0
    for name in models:
        total = 0
        for _, part in d.loc[d.model_name.eq(name)].groupby("week"):
            chosen = part.sort_values("high_risk_probability", ascending=False).head(17)
            total += int((chosen.risk_true >= chosen.high_risk_threshold).sum())
        hits[name] = total
        assert total == int(round(w.loc[w.model_name.eq(name), "true_positive_count"].sum()))
    wide = w.pivot(index="week", columns="model_name", values="mean_log_score")
    better_log_weeks = int((wide["A-S2"] > wide["A-S1"]).sum())

    ranked = pd.read_csv(folder / "week_48_A-S2_ranked.csv")
    assert len(ranked) == 170 and ranked.is_selected.sum() == 17
    assert int((ranked.is_selected & ranked.is_actual_high_risk).sum()) == hits_week48(d)
    assert ranked.risk_rank.tolist() == list(range(1, 171))
    report = {
        "complete": True,
        "trial_count": len(trials),
        "origin_count": 24,
        "prediction_rows": len(d),
        "parameter_rows": len(p),
        "selected_tree": selected,
        "all_24_s2_rho_q": [0.95, 0.02],
        "hits_by_model": hits,
        "s2_better_log_score_weeks": better_log_weeks,
        "week48_s2_hits": hits_week48(d),
        "code_and_data_hashes_match": True,
    }
    (folder / "full_run_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def hits_week48(predictions: pd.DataFrame) -> int:
    part = predictions.loc[predictions.week.eq(48) & predictions.model_name.eq("A-S2")]
    chosen = part.sort_values("high_risk_probability", ascending=False).head(17)
    return int((chosen.risk_true >= chosen.high_risk_threshold).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), ensure_ascii=False, indent=2))
