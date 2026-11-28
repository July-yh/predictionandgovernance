"""Summarize target-week LightGBM log-scale contributions across rolling origins."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def analyze(folder: Path) -> None:
    folder = folder.resolve()
    contributions = pd.read_csv(folder / "development_tree_contributions_log_scale.csv")
    schema = pd.read_csv(folder / "feature_schema_asof.csv")
    forecasts = pd.read_csv(folder / "development_predictions.csv")
    # The audit schema retains the source congestion row as well as its lagged
    # model feature. Contributions contain only the 19 actual tree inputs.
    used = (schema.loc[schema.used.eq(True) & schema.model_feature.isin(contributions.columns),
                       ["model_feature", "feature_group"]]
            .drop_duplicates(subset="model_feature", keep="last"))
    names = used.model_feature.tolist()
    if len(names) != 19 or any(name not in contributions for name in names):
        raise ValueError("Expected exactly 19 recorded model contributions")
    if len(contributions) != 170 * 24:
        raise ValueError("Expected one target-week contribution row per street and origin")
    check = contributions[["street_id", "origin"]].copy()
    check["log_tree_mean_from_contributions"] = (
        contributions[names].sum(axis=1) + contributions.tree_expected_log_density
    )
    s2 = forecasts.loc[forecasts.model_name.eq("A-S2"), ["street_id", "week", "base_prediction"]]
    joined = check.merge(s2, left_on=["street_id", "origin"], right_on=["street_id", "week"],
                         validate="one_to_one")
    max_reconstruction_error = np.max(np.abs(
        joined.log_tree_mean_from_contributions - np.log(joined.base_prediction)
    ))
    if max_reconstruction_error > 1e-6:
        raise AssertionError(f"Tree contribution reconstruction error: {max_reconstruction_error}")
    report = used.copy()
    report["mean_absolute_log_contribution"] = [contributions[name].abs().mean() for name in names]
    report["mean_signed_log_contribution"] = [contributions[name].mean() for name in names]
    total = report.mean_absolute_log_contribution.sum()
    report["absolute_contribution_share"] = report.mean_absolute_log_contribution / total
    report = report.sort_values("mean_absolute_log_contribution", ascending=False)
    report.to_csv(folder / "feature_contribution_summary.csv", index=False, encoding="utf-8-sig")
    groups = report.groupby("feature_group", as_index=False).agg(
        features=("model_feature", "size"),
        summed_mean_absolute_log_contribution=("mean_absolute_log_contribution", "sum"),
        absolute_contribution_share=("absolute_contribution_share", "sum"),
    ).sort_values("absolute_contribution_share", ascending=False)
    groups.to_csv(folder / "feature_group_contribution_summary.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# 结构树的条件风险贡献",
        "",
        f"24个预测起点各自重训一套提升树，对170条街道的目标周预测提取对数尺度特征贡献。19项贡献与树基准值重构树输出的最大绝对误差为{max_reconstruction_error:.2e}。下表的占比以各特征平均绝对对数贡献之和为分母。",
        "",
        "| 信息组 | 特征数 | 平均绝对贡献占比 |",
        "|---|---:|---:|",
    ]
    for row in groups.itertuples(index=False):
        lines.append(f"| {row.feature_group} | {row.features} | {row.absolute_contribution_share:.2%} |")
    lines += [
        "",
        "| 排名 | 特征 | 信息组 | 平均绝对对数贡献 | 占比 |",
        "|---:|---|---|---:|---:|",
    ]
    for rank, row in enumerate(report.itertuples(index=False), start=1):
        lines.append(f"| {rank} | {row.model_feature} | {row.feature_group} | "
                     f"{row.mean_absolute_log_contribution:.4f} | {row.absolute_contribution_share:.2%} |")
    lines += [
        "",
        "这些值显示各输入在已训练结构树中对预测差异的贡献，不是设施增减或天气变化的因果效应。对状态的作用应另读`state_pattern_analysis.md`，两者分别对应条件基线与本地历史修正。",
        "",
    ]
    (folder / "structural_contribution_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(groups.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    analyze(args.folder)
