"""Audit temporal semantics of the archived running covariates without changing data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


RUNNING = ("拥堵指数", "月均出车率分布", "日均出行次数", "日均行驶里程")
MONTHLY = RUNNING[1:]


def audit(data_path: Path) -> dict:
    frame = pd.read_excel(data_path)
    frame["street_id"] = frame["Name_1"].astype(str).str.strip() + "@" + frame["Name"].astype(str).str.strip()
    frame["week_start"] = pd.to_datetime(
        frame["日期区间"].astype(str).str.extract(r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})")[0]
    )
    weeks = pd.Index(sorted(frame["week_start"].unique()))
    assert len(weeks) == 48 and frame["street_id"].nunique() == 170
    assert len(frame) == 170 * 48

    unique_per_week = {}
    for column in RUNNING:
        counts = frame.groupby("week_start")[column].nunique(dropna=False)
        unique_per_week[column] = {
            "mean": float(counts.mean()),
            "min": int(counts.min()),
            "max": int(counts.max()),
            "weeks_with_one_value": int((counts == 1).sum()),
        }

    overlap = []
    for origin in range(25, 49):
        target = pd.Timestamp(weeks[origin - 1])
        previous = pd.Timestamp(weeks[origin - 2])
        previous_days = pd.date_range(previous, periods=7, freq="D")
        days_from_target_month = int(sum(
            day.year == target.year and day.month == target.month for day in previous_days
        ))
        overlap.append({"origin": origin, "target_start": target.date().isoformat(),
                        "previous_week_days_in_target_month": days_from_target_month})

    first_street = frame.loc[frame["street_id"] == frame["street_id"].iloc[0]].sort_values("week_start")
    values = first_street[MONTHLY[0]].to_numpy(float)
    reconstructed = (2 * values[0] + 5 * values[5]) / 7
    blend = {
        "week_5_observed": float(values[4]),
        "two_days_november_plus_five_days_december": float(reconstructed),
        "absolute_difference": float(abs(values[4] - reconstructed)),
    }
    assert blend["absolute_difference"] < 1e-8

    congestion = frame.pivot(index="week_start", columns="street_id", values=RUNNING[0])
    levels = congestion.subtract(congestion.min(axis=1), axis=0).round(3)
    assert np.allclose(levels.to_numpy(), levels.iloc[0].to_numpy()[None, :], atol=0.001)
    report = {
        "data": str(data_path.resolve()),
        "streets": 170, "weeks": 48,
        "unique_values_per_week": unique_per_week,
        "week_5_monthly_blend_example": blend,
        "origins_25_to_48_with_previous_week_overlapping_target_month": sum(
            row["previous_week_days_in_target_month"] > 0 for row in overlap
        ),
        "origin_month_overlap": overlap,
        "congestion_levels_after_subtracting_week_minimum": sorted(np.unique(levels.to_numpy()).tolist()),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"streets": report["streets"], "weeks": report["weeks"],
                      "month_overlap_origins": report["origins_25_to_48_with_previous_week_overlapping_target_month"],
                      "blend_difference": report["week_5_monthly_blend_example"]["absolute_difference"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
