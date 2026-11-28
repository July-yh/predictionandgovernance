"""Full 24-trial TPE and two-finalist state-grid search on monthly as-of inputs.

Default execution performs all 24 tree trials, evaluates the two best trees on
the refined 36-pair state grid, and reruns S0/S1/S2 at origins 25..48 using
the newly selected configuration. It creates a fresh output directory and
never reads old TPE scores or old state calibration caches.
"""

from __future__ import annotations

import argparse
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dynamic_tweedie_state_space as base
import tgb_parameter_search as search
from asof_monthly_features import AsOfFeatureBuilder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT / "Beijing_area_risk_corrected.xlsx")
    parser.add_argument("--edges", type=Path, default=DATA_ROOT / "street_adjacency_edges.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 2 or args.workers < 1:
        raise ValueError("At least two TPE trials and one worker are required")
    output = (args.output or Path(__file__).resolve().parent / (
        "asof_tpe_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )).resolve()
    output.mkdir(parents=True, exist_ok=False)
    study = base.Study(workers=args.workers)
    study.validate()
    raw, audit = base.DataAudit.load(args.data, study)
    streets = sorted(raw.street_id.unique())
    weights = base.DataAudit.weights(args.edges, streets)
    builder = AsOfFeatureBuilder(streets, weights)
    panel = builder.build(raw)
    threshold = float(raw.loc[raw.week < study.first_origin, base.RISK].quantile(.9))
    if threshold <= 0:
        raise ValueError("Initial-period high-risk threshold must be positive")
    audit["time_semantics"] = (
        "Weekly congestion lag1; three operating fields from latest settled month "
        "as of issue date; target-week weather uses the user-confirmed forecast."
    )
    audit["monthly_settlement_provenance"] = (
        "User-confirmed month-end settlement; cross-month weekly blends excluded."
    )
    builder.monthly_values_.to_csv(output / "recovered_monthly_values.csv", index=False, encoding="utf-8-sig")
    builder.asof_assignment_.to_csv(output / "asof_assignment.csv", index=False, encoding="utf-8-sig")
    builder.schema(raw).to_csv(output / "feature_schema_asof.csv", index=False, encoding="utf-8-sig")
    base.write_json(output / "asof_audit.json", builder.audit_summary_)
    base.write_json(output / "data_audit.json", audit)
    base.write_json(output / "run_config.json", {
        "mode": "fresh_asof_monthly_tpe",
        "feature_version": "month_end_asof_v1",
        "study": asdict(study), "trials": args.trials,
        "high_risk_threshold": threshold,
        "data": str(args.data.resolve()),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "edges": str(args.edges.resolve()),
        "edges_sha256": hashlib.sha256(args.edges.read_bytes()).hexdigest(),
        "asof_code_sha256": hashlib.sha256(Path(__file__).with_name("asof_monthly_features.py").read_bytes()).hexdigest(),
        "base_model_sha256": hashlib.sha256((CODE_ROOT / "dynamic_tweedie_state_space.py").read_bytes()).hexdigest(),
        "search_code_sha256": hashlib.sha256((CODE_ROOT / "tgb_parameter_search.py").read_bytes()).hexdigest(),
        "old_search_or_calibration_cache_reused": False,
    })
    print("Beginning fresh as-of TPE search", flush=True)
    best, final_study = search.run_search(panel, builder, study, output, n_trials=args.trials)
    base.write_json(output / "selected_state_study.json", asdict(final_study))
    base.write_json(output / "selected_tree.json", {
        "power": best["power"], "trees": best["trees"],
        "tree_params": best["tree_params"], "search": "tpe",
        "state_stage": best["stage"], "trial_id": best["trial_id"],
        "selection_model": "A-S2",
        "criterion": "Mean one-step Poisson-lognormal log score over origins 25..48",
        "feature_version": "month_end_asof_v1",
    })

    forecaster = base.DynamicForecaster(panel, builder, final_study, output, threshold)
    results = []
    for origin in range(final_study.first_origin, final_study.development_end + 1):
        result = forecaster.origin(
            origin, best["power"], best["trees"],
            calibration_cache=best["cache_dir"], tree_params=best["tree_params"],
        )
        base.export_result(output, result, f"origin_{origin}")
        results.append(result)
        print(f"Final selected model completed origin {origin}", flush=True)
    combined = {
        name: pd.concat([result[name] for result in results], ignore_index=True)
        for name in results[0]
    }
    base.export_result(output, combined, "development")
    weekly = base.Evaluator.weekly(combined["predictions"])
    mean = weekly.groupby("model_name", as_index=False).mean(numeric_only=True).drop(columns="week")
    weekly.to_csv(output / "weekly_metrics.csv", index=False, encoding="utf-8-sig")
    mean.to_csv(output / "mean_weekly_metrics.csv", index=False, encoding="utf-8-sig")
    base.write_json(output / "completion.json", {
        "complete": True, "trials": args.trials,
        "development_origins": list(range(25, 49)),
        "selected_trial": best["trial_id"], "selected_stage": best["stage"],
        "old_cache_reused": False,
        "prediction_rows": int(len(combined["predictions"])),
    })
    print(mean[["model_name", "mean_log_score", "MAE_density", "RMSE_density",
                "AP_high_risk", "Precision_Top10"]].to_string(index=False), flush=True)
    print("Saved:", output, flush=True)


if __name__ == "__main__":
    main()
