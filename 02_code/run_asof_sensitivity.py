"""Recalibrate S0/S1/S2 at all development origins under monthly as-of inputs.

This is a sensitivity run at the *previously selected* structural tree
configuration. It does not claim to reselect that tree configuration.
Use a fresh output directory; no old state calibration or search cache is read.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = ROOT if (ROOT / "dynamic_tweedie_state_space.py").is_file() else Path(__file__).resolve().parent
DATA_ROOT = ROOT if (ROOT / "Beijing_area_risk_corrected.xlsx").is_file() else ROOT / "03_data"
DEFAULT_SELECTED = (ROOT / "tgb_rolling_runs" / "TPE_features19_20260929"
                    if (ROOT / "tgb_rolling_runs" / "TPE_features19_20260929").is_dir()
                    else ROOT / "04_results")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dynamic_tweedie_state_space as base
from asof_monthly_features import AsOfFeatureBuilder


_WORKER = {}


def load_inputs(data: Path, edges: Path, selected_root: Path):
    selected = json.loads((selected_root / "selected_tree.json").read_text(encoding="utf-8"))
    state = json.loads((selected_root / "selected_state_study.json").read_text(encoding="utf-8"))
    for name in ("powers", "trees", "rhos", "qs"):
        state[name] = tuple(state[name])
    state["extra_state_pairs"] = tuple(tuple(pair) for pair in state["extra_state_pairs"])
    study = base.Study(**state)
    study.validate()
    raw, data_audit = base.DataAudit.load(data, study)
    streets = sorted(raw.street_id.unique())
    weights = base.DataAudit.weights(edges, streets)
    builder = AsOfFeatureBuilder(streets, weights)
    panel = builder.build(raw)
    threshold = float(raw.loc[raw.week < study.first_origin, base.RISK].quantile(.9))
    return selected, study, raw, data_audit, builder, panel, threshold


def _init_worker(panel, builder, study, output, threshold, selected):
    _WORKER.update(
        panel=panel, builder=builder, study=study, output=Path(output),
        threshold=threshold, selected=selected,
    )


def _run_origin(origin: int) -> dict:
    context = _WORKER
    target = context["output"] / "origins" / f"origin_{origin:02d}"
    target.mkdir(parents=True, exist_ok=False)
    selected = context["selected"]
    forecaster = base.DynamicForecaster(
        context["panel"], context["builder"], context["study"],
        target, context["threshold"],
    )
    result = forecaster.origin(
        origin, selected["power"], selected["trees"],
        calibration_cache=None, tree_params=selected["tree_params"],
    )
    for name in ("predictions", "parameters", "calibration_grid", "gh_convergence"):
        result[name].to_csv(target / f"{name}.csv", index=False, encoding="utf-8-sig")
    weekly = base.Evaluator.weekly(result["predictions"])
    weekly.to_csv(target / "weekly_metrics.csv", index=False, encoding="utf-8-sig")
    completed = {
        "origin": origin,
        "prediction_rows": int(len(result["predictions"])),
        "parameter_rows": int(len(result["parameters"])),
        "calibrated_from_history": True,
        "used_old_cache": False,
    }
    base.write_json(target / "completed.json", completed)
    return completed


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
        raise ValueError("Only development origins 25..48 are supported")
    if args.workers < 1:
        raise ValueError("Workers must be positive")
    output = (args.output or Path(__file__).resolve().parent / (
        "asof_selected_sensitivity_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "origins").mkdir()

    selected, study, raw, data_audit, builder, panel, threshold = load_inputs(
        args.data, args.edges, args.selected_root,
    )
    data_audit["time_semantics"] = (
        "Weekly congestion uses lag1; three monthly operating fields use the latest "
        "fully settled month as of each week's issue date; weather remains the "
        "user-confirmed target-week forecast."
    )
    data_audit["monthly_settlement_provenance"] = (
        "User-confirmed month-end settlement; original weekly boundary blends are "
        "excluded from monthly source recovery."
    )
    builder.monthly_values_.to_csv(output / "recovered_monthly_values.csv", index=False, encoding="utf-8-sig")
    builder.asof_assignment_.to_csv(output / "asof_assignment.csv", index=False, encoding="utf-8-sig")
    builder.schema(raw).to_csv(output / "feature_schema_asof.csv", index=False, encoding="utf-8-sig")
    base.write_json(output / "asof_audit.json", builder.audit_summary_)
    base.write_json(output / "data_audit.json", data_audit)
    config = {
        "mode": "previous_selected_tree_asof_sensitivity",
        "feature_version": "month_end_asof_v1",
        "origins": sorted(args.origins), "workers": args.workers,
        "selected_tree": selected,
        "state_study": asdict(study),
        "threshold": threshold,
        "data": str(args.data.resolve()),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "edges": str(args.edges.resolve()),
        "edges_sha256": hashlib.sha256(args.edges.read_bytes()).hexdigest(),
        "asof_code_sha256": hashlib.sha256(Path(__file__).with_name("asof_monthly_features.py").read_bytes()).hexdigest(),
        "original_model_sha256": hashlib.sha256((CODE_ROOT / "dynamic_tweedie_state_space.py").read_bytes()).hexdigest(),
        "old_state_cache_reused": False,
        "tree_search_rerun": False,
    }
    base.write_json(output / "run_config.json", config)
    print(f"As-of audit: {builder.audit_summary_}", flush=True)

    initargs = (panel, builder, study, output, threshold, selected)
    if args.workers == 1:
        _init_worker(*initargs)
        for origin in sorted(args.origins):
            completed = _run_origin(origin)
            print(f"Completed origin {completed['origin']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=_init_worker, initargs=initargs) as pool:
            futures = {pool.submit(_run_origin, origin): origin for origin in sorted(args.origins)}
            for future in as_completed(futures):
                completed = future.result()
                print(f"Completed origin {completed['origin']}", flush=True)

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
    base.write_json(output / "completion.json", {
        "complete": True, "origins": sorted(args.origins),
        "prediction_rows": int(len(predictions)),
        "parameter_rows": int(len(parameters)),
        "tree_search_rerun": False, "old_state_cache_reused": False,
    })
    print(mean[["model_name", "mean_log_score", "MAE_density", "RMSE_density",
                "AP_high_risk", "Precision_Top10"]].to_string(index=False), flush=True)
    print("Saved:", output, flush=True)


if __name__ == "__main__":
    main()
