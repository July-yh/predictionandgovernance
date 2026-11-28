"""Independently audit monthly as-of inputs against the archived weekly workbook.

This script does not train a model or alter source data. It writes only the
adjacent independent_asof_validation.json report. The release time used by the
model (first day of the following month at 00:00) is tested as an assumption,
not inferred from the workbook.
"""

from __future__ import annotations

from datetime import timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = (ROOT / "Beijing_area_risk_corrected.xlsx"
          if (ROOT / "Beijing_area_risk_corrected.xlsx").exists()
          else ROOT / "03_data" / "Beijing_area_risk_corrected.xlsx")
EDGES = (ROOT / "street_adjacency_edges.csv"
         if (ROOT / "street_adjacency_edges.csv").exists()
         else ROOT / "03_data" / "street_adjacency_edges.csv")
REPORT = HERE / "independent_asof_validation.json"
MONTHLY = ("月均出车率分布", "日均出行次数", "日均行驶里程")


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_panel() -> pd.DataFrame:
    panel = pd.read_excel(SOURCE)
    dates = panel["日期区间"].astype(str).str.extract(
        r"(?P<start>\d{4}[-/]\d{1,2}[-/]\d{1,2}).*?"
        r"(?P<end>\d{4}[-/]\d{1,2}[-/]\d{1,2})"
    )
    if dates.isna().any().any():
        raise ValueError("An interval is missing its start or end date")
    panel["start"] = pd.to_datetime(dates["start"])
    panel["end"] = pd.to_datetime(dates["end"])
    if not (panel.end - panel.start == timedelta(days=6)).all():
        raise ValueError("The workbook does not contain inclusive seven-day weeks")
    panel["street_id"] = (
        panel["Name_1"].astype(str).str.strip()
        + "@" + panel["Name"].astype(str).str.strip()
    )
    calendar = sorted(panel.start.unique())
    panel["week"] = panel.start.map({day: i + 1 for i, day in enumerate(calendar)})
    if panel.duplicated(["street_id", "week"]).any():
        raise ValueError("Duplicate street-week rows")
    panel["start_month"] = panel.start.dt.to_period("M")
    panel["end_month"] = panel.end.dt.to_period("M")
    return panel


def recover_monthly_independently(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pure = panel.loc[panel.start_month.eq(panel.end_month)].copy()
    counts = pure.groupby(["street_id", "start_month"])[list(MONTHLY)].nunique(dropna=False)
    if counts.ne(1).any().any():
        raise ValueError("Pure weeks disagree within a street and month")
    monthly = (
        pure.groupby(["street_id", "start_month"], as_index=False)[list(MONTHLY)]
        .first().rename(columns={"start_month": "source_month"})
    )
    if monthly[list(MONTHLY)].isna().any().any():
        raise ValueError("Recovered monthly values contain missing data")
    if len(monthly) != panel.street_id.nunique() * monthly.source_month.nunique():
        raise ValueError("Pure weeks do not identify every street-month")
    return monthly, pure


def boundary_reconstruction(panel: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    monthly_index = monthly.set_index(["street_id", "source_month"])
    boundary = panel.loc[panel.start_month.ne(panel.end_month)].copy()
    first = pd.MultiIndex.from_arrays([boundary.street_id, boundary.start_month])
    second = pd.MultiIndex.from_arrays([boundary.street_id, boundary.end_month])
    first_values = monthly_index.reindex(first)[list(MONTHLY)].to_numpy(float)
    second_values = monthly_index.reindex(second)[list(MONTHLY)].to_numpy(float)
    identified = np.isfinite(first_values).all(axis=1) & np.isfinite(second_values).all(axis=1)
    check = boundary.loc[identified].copy()
    values_0 = first_values[identified]
    values_1 = second_values[identified]
    days_0 = (
        check.start_month.dt.to_timestamp(how="end").dt.normalize()
        - check.start
    ).dt.days.to_numpy() + 1
    if not np.all((days_0 >= 1) & (days_0 <= 6)):
        raise ValueError("An identified boundary week has invalid month weights")
    reconstruction = (values_0 * days_0[:, None] + values_1 * (7 - days_0)[:, None]) / 7
    observed = check[list(MONTHLY)].to_numpy(float)
    absolute = np.abs(observed - reconstruction)
    return {
        "boundary_week_count": int(boundary.week.nunique()),
        "boundary_rows_total": int(len(boundary)),
        "boundary_rows_with_two_identified_months": int(len(check)),
        "boundary_rows_without_second_identified_month": int((~identified).sum()),
        "boundary_weeks_not_independently_reconstructable": sorted(
            int(v) for v in boundary.loc[~identified, "week"].unique()
        ),
        "reconstruction_max_absolute_error": {
            name: float(absolute[:, i].max()) for i, name in enumerate(MONTHLY)
        },
        "all_identified_boundary_values_within_5e_minus_6": bool((absolute <= 5e-6).all()),
    }


def compare_actual_features(panel: pd.DataFrame, monthly: pd.DataFrame) -> dict:
    # Import only after building the independent calendar and monthly table.
    sys.dont_write_bytecode = True
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import dynamic_tweedie_state_space as base
    from asof_monthly_features import AsOfFeatureBuilder

    raw, _ = base.DataAudit.load(SOURCE, base.Study())
    streets = sorted(raw.street_id.unique())
    weights = base.DataAudit.weights(EDGES, streets)
    builder = AsOfFeatureBuilder(streets, weights)
    built = builder.build(raw, include_future=True)

    independent = monthly.set_index(["street_id", "source_month"])
    actual = built.loc[built.week.le(48)].copy()
    weeks = panel[["week", "start"]].drop_duplicates().set_index("week").start
    issue_dates = actual.week.map(weeks)
    settled_month = issue_dates.dt.to_period("M") - 1
    lookup = pd.MultiIndex.from_arrays([actual.street_id, settled_month])
    expected = independent.reindex(lookup)[list(MONTHLY)].to_numpy(float)
    got = actual[[f"{name}__asof_month" for name in MONTHLY]].to_numpy(float)
    exact = bool(np.allclose(expected, got, rtol=0, atol=1e-12, equal_nan=True))
    independently_missing_weeks = sorted(
        int(value) for value in actual.loc[np.isnan(expected).all(axis=1), "week"].unique()
    )

    comparable = actual.week.ge(6)
    old_lag_differences = {}
    for i, name in enumerate(MONTHLY):
        old = actual.loc[comparable, f"{name}__lag1"].to_numpy(float)
        new = got[comparable.to_numpy(), i]
        eligible = np.isfinite(old) & np.isfinite(new)
        differing = np.abs(old[eligible] - new[eligible]) > 1e-9
        dev = actual.loc[comparable, "week"].to_numpy()[eligible] >= 25
        old_lag_differences[name] = {
            "comparable_street_weeks_6_to_48": int(eligible.sum()),
            "different_street_weeks_6_to_48": int(differing.sum()),
            "different_development_street_weeks_25_to_48": int((differing & dev).sum()),
            "maximum_absolute_difference": float(np.abs(old[eligible] - new[eligible]).max()),
        }

    assignment = builder.asof_assignment_.copy()
    assignment["available_at"] = pd.to_datetime(assignment.available_at)
    assignment["issue_date"] = pd.to_datetime(assignment.issue_date)
    strict_order = bool((
        assignment.loc[assignment.available_at.notna(), "available_at"]
        <= assignment.loc[assignment.available_at.notna(), "issue_date"]
    ).all())
    first_day_exact = assignment.loc[
        assignment.week.between(25, 48)
        & assignment.available_at.eq(assignment.issue_date),
        ["week", "issue_date", "source_month"],
    ].drop_duplicates()

    return {
        "model_feature_count": len(builder.feature_sets["A"]),
        "old_monthly_weekly_lags_in_tree": sorted(
            f"{name}__lag1" for name in MONTHLY
            if f"{name}__lag1" in builder.feature_sets["A"]
        ),
        "independent_asof_values_match_builder": exact,
        "independently_missing_asof_weeks": independently_missing_weeks,
        "asof_assignment_date_order_valid_under_midnight_assumption": strict_order,
        "weeks_with_release_and_issue_both_at_midnight_in_development": [
            {
                "week": int(row.week),
                "issue_date": row.issue_date.strftime("%Y-%m-%d"),
                "source_month": row.source_month,
            }
            for row in first_day_exact.itertuples()
        ],
        "week_5_asof_month_missing_rows": int(np.isnan(got[actual.week.eq(5).to_numpy()]).all(axis=1).sum()),
        "week_25_source_month": str(assignment.loc[assignment.week.eq(25), "source_month"].iloc[0]),
        "week_48_source_month": str(assignment.loc[assignment.week.eq(48), "source_month"].iloc[0]),
        "old_lag_vs_asof": old_lag_differences,
    }


def main() -> None:
    panel = parse_panel()
    monthly, pure = recover_monthly_independently(panel)
    boundary = boundary_reconstruction(panel, monthly)
    feature = compare_actual_features(panel, monthly)
    summary = {
        "scope": "Read-only audit of monthly source recovery and weekly as-of assignment",
        "source_workbook": str(SOURCE),
        "source_sha256": checksum(SOURCE),
        "adjacency_sha256": checksum(EDGES),
        "asof_implementation_sha256": checksum(HERE / "asof_monthly_features.py"),
        "street_count": int(panel.street_id.nunique()),
        "week_count": int(panel.week.nunique()),
        "source_rows": int(len(panel)),
        "first_week_start": panel.start.min().strftime("%Y-%m-%d"),
        "last_week_end": panel.end.max().strftime("%Y-%m-%d"),
        "pure_week_rows": int(len(pure)),
        "unique_recovered_months": [str(v) for v in sorted(monthly.source_month.unique())],
        "unique_recovered_street_month_rows": int(len(monthly)),
        "reconstructable_source_rows_including_pure": int(len(pure) + boundary["boundary_rows_with_two_identified_months"]),
        "unrecoverable_initial_asof_weeks": feature["independently_missing_asof_weeks"],
        "boundary_reconstruction": boundary,
        "feature_and_time_validation": feature,
        "release_time_assumption": "A completed month is available at 00:00 on the first day of the next month; source workbook does not prove release timestamp or later revisions.",
        "weather_forecast_provenance_audited_here": False,
    }
    checks = {
        "pure_week_values_unique": len(monthly) == panel.street_id.nunique() * monthly.source_month.nunique(),
        "boundary_weighting_within_5e_minus_6": boundary["all_identified_boundary_values_within_5e_minus_6"],
        "new_feature_values_match_independent_asof": feature["independent_asof_values_match_builder"],
        "no_old_monthly_lags_enter_tree": not feature["old_monthly_weekly_lags_in_tree"],
        "tree_has_19_features": feature["model_feature_count"] == 19,
        "asof_dates_ordered_given_midnight_release": feature["asof_assignment_date_order_valid_under_midnight_assumption"],
        "week_5_has_170_missing_monthly_rows": feature["week_5_asof_month_missing_rows"] == 170,
        "only_weeks_1_to_5_lack_a_settled_month": feature["independently_missing_asof_weeks"] == [1, 2, 3, 4, 5],
        "week_25_uses_march": feature["week_25_source_month"] == "2021-03",
        "week_48_uses_august": feature["week_48_source_month"] == "2021-08",
    }
    summary["checks"] = checks
    summary["all_computational_checks_passed"] = all(checks.values())
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "checks": checks}, ensure_ascii=False, indent=2))
    if not summary["all_computational_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
