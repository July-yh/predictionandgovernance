"""Leakage-safe monthly operating features for the archived TGB-SSM panel.

Three source columns contain completed-calendar-month values. The workbook
repeats a month's value on weeks entirely inside that month and blends months
on boundary weeks. We recover each month's original value only from its pure
weeks, then give every forecast week the latest month settled before that
week begins. A weekly boundary blend is never used as a monthly source.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dynamic_tweedie_state_space as base


MONTHLY_SETTLEMENT = ("月均出车率分布", "日均出行次数", "日均行驶里程")
WEEKLY_LAG = ("拥堵指数",)


def _intervals(raw: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    matches = raw["日期区间"].astype(str).str.extract(
        r"(?P<start>\d{4}[-/]\d{1,2}[-/]\d{1,2}).*?"
        r"(?P<end>\d{4}[-/]\d{1,2}[-/]\d{1,2})"
    )
    if matches.isna().any().any():
        raise ValueError("Every weekly interval needs both calendar dates")
    start = pd.to_datetime(matches["start"], errors="raise")
    end = pd.to_datetime(matches["end"], errors="raise")
    if not (end.sub(start) == pd.Timedelta(days=6)).all():
        raise ValueError("Expected inclusive, seven-day weekly intervals")
    return start, end


def recover_monthly_values(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Recover the unique source value for each street and complete month."""
    start, end = _intervals(raw)
    pure_mask = start.dt.to_period("M").eq(end.dt.to_period("M"))
    pure = raw.loc[pure_mask, ["street_id", *MONTHLY_SETTLEMENT]].copy()
    pure["source_month"] = start.loc[pure_mask].dt.to_period("M").to_numpy()

    grouped = pure.groupby(["street_id", "source_month"], sort=True)
    uniqueness = grouped[list(MONTHLY_SETTLEMENT)].nunique(dropna=False)
    if uniqueness.ne(1).any().any():
        examples = uniqueness.loc[uniqueness.ne(1).any(axis=1)].head(5)
        raise ValueError(f"Conflicting values within a pure street-month:\n{examples}")
    monthly = grouped[list(MONTHLY_SETTLEMENT)].first().reset_index()
    if monthly[list(MONTHLY_SETTLEMENT)].isna().any().any():
        raise ValueError("Monthly source value missing in a pure street-month")

    streets = raw.street_id.nunique()
    months = monthly.source_month.nunique()
    if len(monthly) != streets * months:
        raise ValueError("Cannot recover a complete street-by-month panel")
    monthly["available_at"] = (
        monthly.source_month.dt.to_timestamp(how="end").dt.normalize()
        + pd.Timedelta(days=1)
    )
    summary = {
        "source_rule": "A street-month value is taken from whole weeks entirely within that month",
        "pure_week_rows": int(pure_mask.sum()),
        "street_month_rows": int(len(monthly)),
        "streets": int(streets),
        "months": int(months),
        "first_source_month": str(monthly.source_month.min()),
        "last_source_month": str(monthly.source_month.max()),
        "conflicting_street_month_values": 0,
        "settlement_assumption": "The full month becomes available at 00:00 on day one of the next calendar month",
    }
    return monthly, summary


class AsOfFeatureBuilder(base.FeatureBuilder):
    """Replace three weekly lags with monthly values known at issuance."""

    def __init__(self, streets, weights):
        super().__init__(streets, weights)
        self.feature_sets = {
            "A": list(base.STATIC)
            + [f"{name}__lag1" for name in WEEKLY_LAG]
            + [f"{name}__asof_month" for name in MONTHLY_SETTLEMENT]
            + list(base.WEATHER)
            + ["neighbor_risk_lag1"]
        }
        self.monthly_values_: pd.DataFrame | None = None
        self.asof_assignment_: pd.DataFrame | None = None
        self.audit_summary_: dict | None = None

    def build(self, raw: pd.DataFrame, include_future: bool = True) -> pd.DataFrame:
        panel = super().build(raw, include_future=include_future)
        monthly, summary = recover_monthly_values(raw)
        start, _ = _intervals(raw)
        calendar = pd.DataFrame({"week": raw.week.to_numpy(), "issue_date": start.to_numpy()})
        consistency = calendar.groupby("week").issue_date.nunique()
        if consistency.ne(1).any():
            raise ValueError("Week has inconsistent release dates across streets")
        calendar = calendar.drop_duplicates("week")
        if include_future:
            calendar = pd.concat(
                [calendar, pd.DataFrame({
                    "week": [int(raw.week.max()) + 1],
                    "issue_date": [calendar.issue_date.max() + pd.Timedelta(days=7)],
                })],
                ignore_index=True,
            )
        issue_by_week = calendar.set_index("week").issue_date

        query = panel[["street_id", "week"]].copy()
        query["row_id"] = np.arange(len(query))
        query["issue_date"] = query.week.map(issue_by_week)
        if query.issue_date.isna().any():
            raise ValueError("A forecast row lacks an issue date")
        query = query.sort_values(["issue_date", "street_id"])
        source = monthly.sort_values(["available_at", "street_id"])
        joined = pd.merge_asof(
            query,
            source,
            left_on="issue_date",
            right_on="available_at",
            by="street_id",
            direction="backward",
            allow_exact_matches=True,
        ).sort_values("row_id")
        if not np.array_equal(joined.row_id.to_numpy(), np.arange(len(panel))):
            raise AssertionError("As-of merge changed panel row order")
        if joined.available_at.notna().any() and not (
            joined.loc[joined.available_at.notna(), "available_at"]
            <= joined.loc[joined.available_at.notna(), "issue_date"]
        ).all():
            raise AssertionError("As-of join used an unpublished month")

        for name in MONTHLY_SETTLEMENT:
            panel[f"{name}__asof_month"] = joined[name].to_numpy()
        audit = joined[["street_id", "week", "issue_date", "source_month", "available_at"]].copy()
        audit["source_month"] = audit.source_month.astype(str).replace("NaT", "")
        if not audit.loc[audit.week.eq(5), "available_at"].isna().all():
            raise AssertionError("Week 5 must not have a month already settled in this workbook")
        if audit.loc[audit.week.ge(6) & audit.week.le(int(raw.week.max())), "available_at"].isna().any():
            raise AssertionError("A later historical week has no settled month")
        summary.update({
            "weeks_without_source": sorted(int(v) for v in audit.loc[audit.available_at.isna(), "week"].unique()),
            "week_5_monthly_missing_rows": int(audit.loc[audit.week.eq(5), "available_at"].isna().sum()),
            "week_6_source_months": sorted(audit.loc[audit.week.eq(6), "source_month"].unique().tolist()),
            "week_48_source_months": sorted(audit.loc[audit.week.eq(48), "source_month"].unique().tolist()),
            "monthly_columns": list(MONTHLY_SETTLEMENT),
            "weekly_lag_columns": list(WEEKLY_LAG),
            "tree_feature_count": len(self.feature_sets["A"]),
        })
        self.monthly_values_ = monthly
        self.asof_assignment_ = audit
        self.audit_summary_ = summary
        return panel

    def schema(self, raw: pd.DataFrame) -> pd.DataFrame:
        frame = super().schema(raw)
        frame["lag"] = frame["lag"].astype(object)
        for name in MONTHLY_SETTLEMENT:
            source_row = frame.feature.eq(name)
            frame.loc[source_row, "feature_group"] = "month_end_settlement_source"
            frame.loc[source_row, "lag"] = "settled_after_month_end"
            frame.loc[source_row, "used"] = False
            frame.loc[source_row, "model_feature"] = ""
            frame.loc[source_row, "available_at_prediction_time"] = False
            frame.loc[source_row, "potential_leakage"] = True
            frame.loc[source_row, "notes"] = "Current-month source unavailable; derive settled-month as-of feature"
            old_lag_row = frame.feature.eq(f"{name}__lag1")
            frame.loc[old_lag_row, "used"] = False
            frame.loc[old_lag_row, "model_feature"] = ""
            frame.loc[old_lag_row, "available_at_prediction_time"] = False
            frame.loc[old_lag_row, "potential_leakage"] = True
            frame.loc[old_lag_row, "notes"] = "Superseded: weekly lag can contain an unsettled month"
            frame = pd.concat([frame, pd.DataFrame([{
                "feature": f"{name}__asof_month",
                "feature_group": "settled_month_asof",
                "lag": "last_closed_month",
                "used": True,
                "model_feature": f"{name}__asof_month",
                "available_at_prediction_time": True,
                "potential_leakage": False,
                "notes": "Latest recovered monthly value published before the weekly issue date",
            }])], ignore_index=True)
        return frame
