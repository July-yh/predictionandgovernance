"""Benchmark local lag1+roll4 tree features against the selected A-S2 model.

The comparator uses the same newly selected tree hyperparameters, but its own
21-input tree is retrained at each origin. Its count layer is independently
calibrated with rho=0, so local accident history enters via conventional tree
features rather than a propagated latent state. Monthly inputs remain as-of.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = ROOT if (ROOT / "dynamic_tweedie_state_space.py").is_file() else Path(__file__).resolve().parent
DATA_ROOT = ROOT if (ROOT / "Beijing_area_risk_corrected.xlsx").is_file() else ROOT / "03_data"
DEFAULT_SELECTED = (Path(__file__).resolve().parent / "asof_tpe_24trials_full"
                    if (Path(__file__).resolve().parent / "asof_tpe_24trials_full").is_dir()
                    else ROOT / "04_results" / "month_end_asof_tpe")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dynamic_tweedie_state_space as base
from asof_monthly_features import AsOfFeatureBuilder


class AsOfLagFeatureBuilder(AsOfFeatureBuilder):
    """Add only completed local accident lag and four-week rolling density."""

    def __init__(self, streets, weights):
        super().__init__(streets, weights)
        self._b_features = self.feature_sets["A"] + ["local_risk_lag1", "local_risk_roll4"]

    def build(self, raw: pd.DataFrame, include_future: bool = True) -> pd.DataFrame:
        # The parent builder audits its 19-input A schema during construction.
        # Switch to B only after that audit so the forecaster fits B alone.
        panel = super().build(raw, include_future=include_future)
        self.feature_sets = {"B": self._b_features}
        return panel

    def schema(self, raw: pd.DataFrame) -> pd.DataFrame:
        frame = super().schema(raw)
        for name in ("local_risk_lag1", "local_risk_roll4"):
            mask = frame.feature.eq(name)
            frame.loc[mask, "used"] = True
            frame.loc[mask, "model_feature"] = name
            frame.loc[mask, "notes"] = "Completed local accident history; comparator B input"
        return frame


_WORKER = {}


def _init_worker(panel, builder, study, output, threshold, selected):
    _WORKER.update(
        panel=panel, builder=builder, study=study, output=Path(output),
        threshold=threshold, selected=selected,
    )


def _run_origin(origin: int) -> dict:
    c = _WORKER
    target = c["output"] / "origins" / f"origin_{origin:02d}"
    target.mkdir(parents=True, exist_ok=False)
    forecaster = base.DynamicForecaster(c["panel"], c["builder"], c["study"], target, c["threshold"])
    selected = c["selected"]
    result = forecaster.origin(
        origin, selected["power"], selected["trees"],
        calibration_cache=None, tree_params=selected["tree_params"],
    )
    predictions = result["predictions"].query('model_name == "B-S1"').copy()
    parameters = result["parameters"].query('model_name == "B-S1"').copy()
    if len(predictions) != len(c["builder"].streets) or len(parameters) != 1:
        raise AssertionError("Expected one B-S1 prediction per street and one parameter row")
    predictions.to_csv(target / "predictions.csv", index=False, encoding="utf-8-sig")
    parameters.to_csv(target / "parameters.csv", index=False, encoding="utf-8-sig")
    result["calibration_grid"].to_csv(target / "calibration_grid.csv", index=False, encoding="utf-8-sig")
    base.Evaluator.weekly(predictions).to_csv(target / "weekly_metrics.csv", index=False, encoding="utf-8-sig")
    base.write_json(target / "completed.json", {
        "origin": origin, "prediction_rows": len(predictions),
        "rho_fixed_at_zero": True, "q_recalibrated": True,
        "old_state_cache_reused": False,
    })
    return {"origin": origin, "prediction_rows": len(predictions)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT / "Beijing_area_risk_corrected.xlsx")
    parser.add_argument("--edges", type=Path, default=DATA_ROOT / "street_adjacency_edges.csv")
    parser.add_argument("--selected-root", type=Path,
                        default=DEFAULT_SELECTED)
    parser.add_argument("--origins", type=int, nargs="+", default=list(range(25, 49)))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.origins or len(set(args.origins)) != len(args.origins):
        raise ValueError("Origins must be nonempty and unique")
    if not all(25 <= value <= 48 for value in args.origins):
        raise ValueError("Origins must lie in 25..48")
    if args.workers < 1:
        raise ValueError("Workers must be positive")
    selected_root = args.selected_root.resolve()
    if not (selected_root / "completion.json").exists():
        raise FileNotFoundError("Complete fresh as-of TPE run required before comparator")
    selected = json.loads((selected_root / "selected_tree.json").read_text(encoding="utf-8"))
    state = json.loads((selected_root / "selected_state_study.json").read_text(encoding="utf-8"))
    for name in ("powers", "trees", "rhos", "qs"):
        state[name] = tuple(state[name])
    state["extra_state_pairs"] = tuple(tuple(pair) for pair in state["extra_state_pairs"])
    full_study = base.Study(**state)
    full_study.validate()
    independent_q = sorted({float(q) for rho, q in full_study.state_pairs if rho == 0})
    study = replace(full_study, rhos=(0.0,), qs=tuple(independent_q), extra_state_pairs=(),
                    workers=args.workers)
    study.validate()

    output = (args.output or Path(__file__).resolve().parent / (
        "asof_local_lags_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "origins").mkdir()
    raw, data_audit = base.DataAudit.load(args.data, study)
    streets = sorted(raw.street_id.unique())
    weights = base.DataAudit.weights(args.edges, streets)
    builder = AsOfLagFeatureBuilder(streets, weights)
    panel = builder.build(raw)
    if len(builder.feature_sets["B"]) != 21:
        raise AssertionError("Comparator should have 21 inputs")
    if panel.loc[panel.week.ge(5), ["local_risk_lag1", "local_risk_roll4"]].isna().any().any():
        raise AssertionError("Local history must exist at every fitted week")
    threshold = float(raw.loc[raw.week < study.first_origin, base.RISK].quantile(.9))
    data_audit["time_semantics"] = (
        "Weekly congestion and local accidents use completed-week lags; three "
        "monthly operating inputs use latest settled month at issue date; target "
        "weather follows the same user-confirmed forecast assumption as A-S2."
    )
    builder.schema(raw).to_csv(output / "feature_schema_asof_lags.csv", index=False, encoding="utf-8-sig")
    builder.asof_assignment_.to_csv(output / "asof_assignment.csv", index=False, encoding="utf-8-sig")
    base.write_json(output / "asof_audit.json", builder.audit_summary_)
    base.write_json(output / "data_audit.json", data_audit)
    base.write_json(output / "run_config.json", {
        "mode": "asof_21_input_local_history_comparator",
        "feature_version": "month_end_asof_plus_local_lag1_roll4_v1",
        "origins": sorted(args.origins), "workers": args.workers,
        "features": builder.feature_sets["B"],
        "selected_tree_source": str(selected_root),
        "selected_tree": selected,
        "full_selected_state_study": asdict(full_study),
        "comparator_state_study": asdict(study),
        "threshold": threshold,
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "edges_sha256": hashlib.sha256(args.edges.read_bytes()).hexdigest(),
        "asof_code_sha256": hashlib.sha256(Path(__file__).with_name("asof_monthly_features.py").read_bytes()).hexdigest(),
        "base_model_sha256": hashlib.sha256((CODE_ROOT / "dynamic_tweedie_state_space.py").read_bytes()).hexdigest(),
        "old_state_cache_reused": False,
        "tree_hyperparameter_search_rerun_for_comparator": False,
    })
    initargs = (panel, builder, study, output, threshold, selected)
    if args.workers == 1:
        _init_worker(*initargs)
        for origin in sorted(args.origins):
            print("Completed comparator origin", _run_origin(origin)["origin"], flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=_init_worker, initargs=initargs) as pool:
            futures = {pool.submit(_run_origin, origin): origin for origin in sorted(args.origins)}
            for future in as_completed(futures):
                print("Completed comparator origin", future.result()["origin"], flush=True)

    predictions = pd.concat([
        pd.read_csv(output / "origins" / f"origin_{origin:02d}" / "predictions.csv")
        for origin in sorted(args.origins)
    ], ignore_index=True)
    parameters = pd.concat([
        pd.read_csv(output / "origins" / f"origin_{origin:02d}" / "parameters.csv")
        for origin in sorted(args.origins)
    ], ignore_index=True)
    weekly = base.Evaluator.weekly(predictions)
    mean = weekly.groupby("model_name", as_index=False).mean(numeric_only=True).drop(columns="week")
    predictions.to_csv(output / "development_predictions.csv", index=False, encoding="utf-8-sig")
    parameters.to_csv(output / "development_parameters.csv", index=False, encoding="utf-8-sig")
    weekly.to_csv(output / "weekly_metrics.csv", index=False, encoding="utf-8-sig")
    mean.to_csv(output / "mean_weekly_metrics.csv", index=False, encoding="utf-8-sig")
    if sorted(args.origins) == list(range(25, 49)):
        baseline = pd.read_csv(selected_root / "mean_weekly_metrics.csv").set_index("model_name")
        new = mean.set_index("model_name")
        columns = ["mean_log_score", "MAE_density", "RMSE_density", "AP_high_risk", "Precision_Top10"]
        compared = pd.DataFrame([baseline.loc["A-S2", columns], new.loc["B-S1", columns]],
                                index=["A-S2", "B-S1"]).reset_index(names="model_name")
        compared.to_csv(output / "comparison_to_selected_A_S2.csv", index=False, encoding="utf-8-sig")
    base.write_json(output / "completion.json", {
        "complete": True, "origins": sorted(args.origins),
        "prediction_rows": len(predictions), "parameter_rows": len(parameters),
        "feature_count": 21, "rho_fixed_at_zero": True,
    })
    print(mean[["model_name", "mean_log_score", "MAE_density", "RMSE_density",
                "AP_high_risk", "Precision_Top10"]].to_string(index=False), flush=True)
    print("Saved:", output, flush=True)


if __name__ == "__main__":
    main()
