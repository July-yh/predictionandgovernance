"""Compare structural baseline and inherited local state in rolling forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_NAMES = {
    (False, False): "低条件基线—负状态",
    (False, True): "低条件基线—正状态",
    (True, False): "高条件基线—负状态",
    (True, True): "高条件基线—正状态",
}


def analyze(folder: Path) -> None:
    path = folder / "development_predictions.csv"
    frame = pd.read_csv(path)
    required = {"street_id", "week", "model_name", "calibrated_base_risk", "prior_m",
                "risk_pred", "risk_true", "area", "count_true", "high_risk_threshold",
                "log_score", "high_risk_probability"}
    if required - set(frame):
        raise ValueError(f"Missing columns: {sorted(required - set(frame))}")
    s2 = frame.loc[frame.model_name.eq("A-S2")].copy()
    s1 = frame.loc[frame.model_name.eq("A-S1"), ["street_id", "week", "risk_pred", "log_score",
                                                       "high_risk_probability"]].copy()
    s1 = s1.rename(columns={"risk_pred": "risk_pred_s1", "log_score": "log_score_s1",
                            "high_risk_probability": "high_risk_probability_s1"})
    paired = s2.merge(s1, on=["street_id", "week"], validate="one_to_one", sort=False)
    if len(paired) != 170 * 24:
        raise ValueError("Expected 170 streets over 24 weeks")
    high_base = paired.calibrated_base_risk.ge(paired.high_risk_threshold)
    positive_state = paired.prior_m.gt(0)
    paired["risk_pattern"] = [GROUP_NAMES[a, b] for a, b in zip(high_base, positive_state)]
    paired["actual_high_risk"] = paired.count_true.to_numpy() >= np.ceil(
        paired.area.to_numpy() * paired.high_risk_threshold.to_numpy()
    )
    paired["log_score_gain"] = paired.log_score - paired.log_score_s1
    paired["absolute_error_gain"] = (
        (paired.risk_true - paired.risk_pred_s1).abs()
        - (paired.risk_true - paired.risk_pred).abs()
    )
    paired["brier_gain"] = (
        (paired.actual_high_risk - paired.high_risk_probability_s1) ** 2
        - (paired.actual_high_risk - paired.high_risk_probability) ** 2
    )
    paired["selected_top17"] = False
    for week, index in paired.groupby("week", sort=False).groups.items():
        subset = paired.loc[index]
        order = np.argsort(-subset.high_risk_probability.to_numpy(), kind="stable")[:17]
        paired.loc[subset.iloc[order].index, "selected_top17"] = True
    paired["top17_hit"] = paired.selected_top17 & paired.actual_high_risk

    rows = []
    for name, group in paired.groupby("risk_pattern", sort=False):
        rows.append({
            "risk_pattern": name,
            "street_weeks": len(group),
            "street_week_share": len(group) / len(paired),
            "mean_structural_baseline": group.calibrated_base_risk.mean(),
            "mean_prior_state": group.prior_m.mean(),
            "mean_S2_risk": group.risk_pred.mean(),
            "actual_high_risk_rate": group.actual_high_risk.mean(),
            "mean_log_score_gain_S2_vs_S1": group.log_score_gain.mean(),
            "mean_absolute_error_gain_S2_vs_S1": group.absolute_error_gain.mean(),
            "mean_high_risk_brier_gain_S2_vs_S1": group.brier_gain.mean(),
            "top17_selected": int(group.selected_top17.sum()),
            "top17_hits": int(group.top17_hit.sum()),
        })
    summary = pd.DataFrame(rows).sort_values("risk_pattern")
    summary.to_csv(folder / "state_pattern_summary.csv", index=False, encoding="utf-8-sig")
    paired[["street_id", "week", "risk_pattern", "calibrated_base_risk", "prior_m",
            "risk_pred", "risk_pred_s1", "risk_true", "actual_high_risk", "selected_top17",
            "top17_hit", "log_score_gain", "absolute_error_gain", "brier_gain"]].to_csv(
        folder / "state_pattern_street_weeks.csv", index=False, encoding="utf-8-sig"
    )
    lines = [
        "# 条件基线与本地状态：讨论分析主线",
        "",
        "将每个街道—周的条件基线与发布前状态放在同一平面，分辨高风险是由条件预期支撑、由本地事故历史上调，还是二者共同形成。高条件基线定义为S2的校准结构密度达到固定高风险阈值；正状态定义为预测前AR(1)状态均值大于0。分组仅描述模型预测结构，不能视为事故原因的独立鉴别。",
        "",
        "| 风险模式 | 街道—周数 | 实际高风险率 | S2均值风险 | S2较S1平均对数评分增益 | Top17命中/选中 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.risk_pattern} | {row.street_weeks} | {row.actual_high_risk_rate:.3f} | "
            f"{row.mean_S2_risk:.3f} | {row.mean_log_score_gain_S2_vs_S1:.4f} | "
            f"{row.top17_hits}/{row.top17_selected} |"
        )
    lines += [
        "",
        "讨论可沿三个问题展开：第一，哪些可观测条件形成高基线；第二，哪些街道的本地记录把风险持续上调或下调；第三，状态修正是否真正改变Top17筛查名单并增加命中。低条件基线—正状态重点检验结构模型遗漏的持续高风险，高条件基线—负状态重点检验历史信息能否及时降低优先级；突然反转周用于分析AR(1)记忆的调整滞后。",
        "",
        "逐街道—周分组、状态与评分增益见`state_pattern_street_weeks.csv`；四组汇总见`state_pattern_summary.csv`。",
        "",
    ]
    (folder / "state_pattern_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    analyze(args.folder.resolve())
