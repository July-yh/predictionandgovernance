"""Audit structural risk, local state direction, and Top-10% reallocation.

Reads the archived predictions without refitting a model. All groups are defined
from S2's pre-observation forecast: its calibrated structural mean and prior
state mean. Outcomes enter only the descriptive scores and hit counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["week", "street_id"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_keys(predictions: pd.DataFrame, model_name: str) -> set[tuple[int, str]]:
    """Replicate the experiment's weekly stable probability ranking."""
    subset = predictions.loc[predictions.model_name.eq(model_name)]
    keys: set[tuple[int, str]] = set()
    for week, block in subset.groupby("week", sort=True):
        top_n = int(np.ceil(0.1 * len(block)))
        positions = np.argsort(-block.high_risk_probability.to_numpy(), kind="stable")[:top_n]
        for street_id in block.iloc[positions].street_id:
            keys.add((int(week), str(street_id)))
    return keys


def make_group_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (base_class, state_class), group in frame.groupby(
        ["structural_class", "state_class"], sort=True, observed=True
    ):
        selected_s2 = int(group.selected_S2.sum())
        actual_high = int(group.actual_high.sum())
        hits_s2 = int(group.hit_S2.sum())
        rows.append(
            dict(
                structural_class=base_class,
                state_class=state_class,
                street_weeks=len(group),
                distinct_streets=int(group.street_id.nunique()),
                actual_high_count=actual_high,
                actual_high_rate=float(group.actual_high.mean()),
                mean_calibrated_structural_density=float(group.calibrated_base_risk.mean()),
                mean_prior_state=float(group.prior_m.mean()),
                mean_S2_predicted_density=float(group.risk_pred.mean()),
                mean_S2_high_risk_probability=float(group.high_risk_probability.mean()),
                mean_observed_density=float(group.risk_true.mean()),
                S2_selected=selected_s2,
                S2_hits=hits_s2,
                S2_selected_precision=hits_s2 / selected_s2 if selected_s2 else np.nan,
                share_of_S2_hits=hits_s2 / int(frame.hit_S2.sum()),
                fraction_of_group_high_risk_selected=hits_s2 / actual_high if actual_high else np.nan,
            )
        )
    return pd.DataFrame(rows)


def make_reallocation_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (base_class, state_class), group in frame.groupby(
        ["structural_class", "state_class"], sort=True, observed=True
    ):
        rows.append(
            dict(
                structural_class=base_class,
                state_class=state_class,
                street_weeks=len(group),
                S1_selected=int(group.selected_S1.sum()),
                S1_hits=int(group.hit_S1.sum()),
                S2_selected=int(group.selected_S2.sum()),
                S2_hits=int(group.hit_S2.sum()),
                common_selected=int(group.common_selected.sum()),
                common_hits=int((group.common_selected & group.actual_high).sum()),
                newly_selected_by_S2=int(group.newly_selected_by_S2.sum()),
                newly_selected_hits=int((group.newly_selected_by_S2 & group.actual_high).sum()),
                replaced_from_S1=int(group.replaced_from_S1.sum()),
                replaced_hits=int((group.replaced_from_S1 & group.actual_high).sum()),
                net_hits_S2_minus_S1=int(group.hit_S2.sum() - group.hit_S1.sum()),
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path, help="Archive root containing 04_results")
    parser.add_argument("--output", required=True, type=Path, help="Output folder")
    args = parser.parse_args()
    package, output = args.package.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    result_dir = package / "04_results"
    prediction_path = result_dir / "development_predictions.csv"
    selected_path = result_dir / "all_weeks_selected_high_risk.csv"
    config_path = result_dir / "run_config.json"
    predictions = pd.read_csv(prediction_path)
    archived_selected = pd.read_csv(selected_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert not predictions.duplicated(["model_name", *KEY]).any()
    assert set(predictions.model_name) == {"A-S0", "A-S1", "A-S2"}
    assert predictions.week.nunique() == 24 and predictions.week.min() == 25 and predictions.week.max() == 48
    assert predictions.groupby(["model_name", "week"]).size().eq(170).all()
    threshold = float(config["high_risk_threshold"])
    assert np.allclose(predictions.high_risk_threshold, threshold, rtol=0, atol=1e-12)
    assert predictions.area.gt(0).all()
    assert predictions.count_true.ge(0).all()

    selected = {name: selected_keys(predictions, name) for name in ("A-S0", "A-S1", "A-S2")}
    assert all(len(keys) == 24 * 17 for keys in selected.values())
    archived_keys = set(
        zip(archived_selected.model_name, archived_selected.week, archived_selected.street_id)
    )
    recomputed_keys = {
        (model, week, street)
        for model, keys in selected.items()
        for week, street in keys
    }
    assert archived_selected.is_selected.all() and len(archived_keys) == len(archived_selected)
    assert recomputed_keys == archived_keys, "Recomputed selections differ from archived selections"
    archived_event = archived_selected.count_true.ge(
        np.ceil(archived_selected.area * threshold).astype("int64")
    )
    assert archived_event.eq(archived_selected.is_actual_high_risk).all()

    frame = predictions.loc[predictions.model_name.eq("A-S2")].copy()
    assert len(frame) == 24 * 170
    assert frame.prior_m.ne(0).all(), "This four-way split requires nonzero S2 prior state means"
    frame["structural_class"] = np.where(
        frame.calibrated_base_risk.ge(threshold), "structural_high", "structural_low"
    )
    frame["state_class"] = np.where(frame.prior_m.gt(0), "prior_positive", "prior_negative")
    frame["actual_high"] = frame.count_true.ge(np.ceil(frame.area * threshold).astype("int64"))
    frame["selected_S1"] = [
        (int(week), str(street)) in selected["A-S1"]
        for week, street in frame[KEY].itertuples(index=False, name=None)
    ]
    frame["selected_S2"] = [
        (int(week), str(street)) in selected["A-S2"]
        for week, street in frame[KEY].itertuples(index=False, name=None)
    ]
    frame["hit_S1"] = frame.selected_S1 & frame.actual_high
    frame["hit_S2"] = frame.selected_S2 & frame.actual_high
    frame["common_selected"] = frame.selected_S1 & frame.selected_S2
    frame["newly_selected_by_S2"] = frame.selected_S2 & ~frame.selected_S1
    frame["replaced_from_S1"] = frame.selected_S1 & ~frame.selected_S2
    assert int(frame.actual_high.sum()) == 651
    assert (int(frame.selected_S1.sum()), int(frame.hit_S1.sum())) == (408, 312)
    assert (int(frame.selected_S2.sum()), int(frame.hit_S2.sum())) == (408, 333)

    summary = make_group_summary(frame)
    reallocation = make_reallocation_summary(frame)
    weekly = frame.groupby("week", sort=True).agg(
        S1_selected=("selected_S1", "sum"), S1_hits=("hit_S1", "sum"),
        S2_selected=("selected_S2", "sum"), S2_hits=("hit_S2", "sum"),
        common_selected=("common_selected", "sum"),
        newly_selected_by_S2=("newly_selected_by_S2", "sum"),
        replaced_from_S1=("replaced_from_S1", "sum"),
    ).reset_index()
    weekly["net_hits_S2_minus_S1"] = weekly.S2_hits - weekly.S1_hits
    assert weekly.S1_selected.eq(17).all() and weekly.S2_selected.eq(17).all()
    assert weekly.newly_selected_by_S2.eq(weekly.replaced_from_S1).all()
    assert len(summary) == 4 and summary.street_weeks.sum() == 4080
    assert reallocation.newly_selected_by_S2.sum() == reallocation.replaced_from_S1.sum()
    assert reallocation.net_hits_S2_minus_S1.sum() == 21

    summary.to_csv(output / "risk_composition_quadrants.csv", index=False, encoding="utf-8-sig")
    reallocation.to_csv(output / "risk_composition_s1_s2_reallocation.csv", index=False, encoding="utf-8-sig")
    weekly.to_csv(output / "risk_composition_weekly_reallocation.csv", index=False, encoding="utf-8-sig")
    rules = {
        "status": "Descriptive decomposition of archived S2 forecasts; no model is refitted",
        "periods": "Weeks 25 through 48; 170 streets in each week",
        "high_risk_density_threshold": threshold,
        "structural_high_rule": "S2 calibrated_base_risk = exp(f + a_S2) >= fixed threshold",
        "prior_positive_rule": "S2 prior_m > 0 before observing the target week's accident count",
        "zero_prior_means": int(frame.prior_m.eq(0).sum()),
        "actual_high_rule": "count_true >= ceil(area * fixed threshold)",
        "ranking": "For each model and week, select ceil(0.10 * 170) = 17 streets by descending high_risk_probability; stable ties follow source CSV row order",
        "archived_selection_match": True,
        "archived_hit_labels_match_count_threshold": True,
        "S1_group_assignment": "S1-selected streets are assigned to categories defined by their S2 pre-observation baseline and prior state; S1 has no local state memory",
        "mean_correction_caution": "prior_m < 0 need not imply S2 mean density is below calibrated_base_risk, since mean density multiplies exp(prior_m + prior_P / 2)",
        "negative_state_but_mean_up_count": int(((frame.prior_m < 0) & (frame.prior_m + frame.prior_P / 2 > 0)).sum()),
        "interpretation_limit": "Categories are model-derived and unbalanced; group composition and hit differences do not separately identify the causal effect of rho. S1 and S2 also recalibrate a and q.",
        "totals": {
            "street_weeks": len(frame), "actual_high": int(frame.actual_high.sum()),
            "S1_selected": int(frame.selected_S1.sum()), "S1_hits": int(frame.hit_S1.sum()),
            "S2_selected": int(frame.selected_S2.sum()), "S2_hits": int(frame.hit_S2.sum()),
            "common_selected": int(frame.common_selected.sum()),
            "common_hits": int((frame.common_selected & frame.actual_high).sum()),
            "newly_selected_by_S2": int(frame.newly_selected_by_S2.sum()),
            "newly_selected_hits": int((frame.newly_selected_by_S2 & frame.actual_high).sum()),
            "replaced_from_S1": int(frame.replaced_from_S1.sum()),
            "replaced_hits": int((frame.replaced_from_S1 & frame.actual_high).sum()),
            "net_hits_S2_minus_S1": int(frame.hit_S2.sum() - frame.hit_S1.sum()),
        },
        "source_sha256": {
            str(path.relative_to(package)): sha256(path)
            for path in (prediction_path, selected_path, config_path)
        },
    }
    (output / "risk_composition_rules.json").write_text(
        json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(reallocation.to_string(index=False))
    print(json.dumps(rules["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
