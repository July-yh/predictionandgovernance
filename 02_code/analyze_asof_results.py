"""Summarize a completed as-of TGB-SSM rolling experiment from raw outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def require_columns(frame: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing {sorted(missing)} in {source}")


def fmt(number: float, places: int = 5) -> str:
    return f"{number:.{places}f}"


def run(folder: Path, old_folder: Path | None) -> None:
    folder = folder.resolve()
    completion_path = folder / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if not completion.get("complete"):
        raise ValueError("The rolling run is incomplete")
    predictions_path = folder / "development_predictions.csv"
    weekly_path = folder / "weekly_metrics.csv"
    params_path = folder / "development_parameters.csv"
    predictions = pd.read_csv(predictions_path)
    weekly = pd.read_csv(weekly_path)
    params = pd.read_csv(params_path)
    require_columns(predictions, ["model_name", "week", "street_id", "area", "count_true",
                                  "risk_pred", "risk_true", "high_risk_threshold",
                                  "high_risk_probability"], predictions_path)
    require_columns(weekly, ["model_name", "week", "mean_log_score", "MAE_density",
                             "RMSE_density", "AP_high_risk", "true_positive_count",
                             "Precision_Top10", "high_risk_brier", "interval_coverage",
                             "interval_width_density"], weekly_path)
    require_columns(params, ["origin", "model_name", "rho", "q"], params_path)
    models = ("A-S0", "A-S1", "A-S2")
    if len(predictions) != 170 * 24 * 3 or len(params) != 24 * 3 or len(weekly) != 24 * 3:
        raise ValueError("Unexpected output size for 170 streets, 24 origins and three specifications")
    if set(weekly.model_name) != set(models) or set(params.model_name) != set(models):
        raise ValueError("The three specifications are not present")
    if sorted(weekly.week.unique().tolist()) != list(range(25, 49)):
        raise ValueError("The 24 rolling origins are incomplete")

    mean = weekly.groupby("model_name", sort=False).mean(numeric_only=True)
    week_pivot = weekly.pivot(index="week", columns="model_name", values="mean_log_score")
    s2_better_s1 = int((week_pivot["A-S2"] > week_pivot["A-S1"]).sum())
    s1_better_s0 = int((week_pivot["A-S1"] > week_pivot["A-S0"]).sum())
    hit = weekly.groupby("model_name")["true_positive_count"].sum()
    s2, s1 = mean.loc["A-S2"], mean.loc["A-S1"]
    mae_gain = (s1.MAE_density - s2.MAE_density) / s1.MAE_density * 100
    rmse_gain = (s1.RMSE_density - s2.RMSE_density) / s1.RMSE_density * 100
    state = params.loc[params.model_name.eq("A-S2"), ["rho", "q"]].value_counts().reset_index(name="origins")
    s1_state = params.loc[params.model_name.eq("A-S1"), "q"].value_counts().reset_index(name="origins")

    week48 = predictions.loc[predictions.week.eq(48) & predictions.model_name.eq("A-S2")].copy()
    if len(week48) != 170:
        raise ValueError("Week 48 must have 170 A-S2 street predictions")
    # Stable sorting matches Evaluator.weekly, which uses np.argsort(kind='stable').
    week48 = week48.sort_values("high_risk_probability", ascending=False, kind="stable").reset_index(drop=True)
    week48["risk_rank"] = np.arange(1, len(week48) + 1)
    week48["is_selected"] = week48.risk_rank.le(17)
    count_cutoff = np.ceil(week48.area.to_numpy() * week48.high_risk_threshold.to_numpy())
    week48["is_actual_high_risk"] = week48.count_true.to_numpy() >= count_cutoff
    week48["selection_result"] = np.select(
        [week48.is_selected & week48.is_actual_high_risk,
         week48.is_selected & ~week48.is_actual_high_risk,
         ~week48.is_selected & week48.is_actual_high_risk],
        ["命中", "误报", "漏报"], default="未选中且非高风险",
    )
    week48.to_csv(folder / "week_48_A-S2_ranked.csv", index=False, encoding="utf-8-sig")
    week48_hit = int((week48.is_selected & week48.is_actual_high_risk).sum())
    reported48 = int(weekly.loc[weekly.week.eq(48) & weekly.model_name.eq("A-S2"), "true_positive_count"].iloc[0])
    if week48_hit != reported48:
        raise AssertionError(f"Reconstructed rank hits {week48_hit}, reported {reported48}")

    selected = folder / "selected_tree.json"
    tree = json.loads(selected.read_text(encoding="utf-8")) if selected.exists() else None
    lines = [
        "# 月末信息集下的TGB-SSM滚动结果",
        "",
        "三项月度运行指标按预测发布前最近已结算月份输入；拥堵与邻域风险取上一周，目标周环境字段取发布前预报。以下为第25—48周的逐周滚动结果。",
        "",
    ]
    if tree is not None:
        t = tree["tree_params"]
        lines += [
            "## 选中配置",
            "",
            f"24组TPE候选和两组入围树的细网格复评后，选择第{tree['trial_id']}组（{tree['state_stage']}状态网格）：Tweedie幂参数{fmt(tree['power'], 6)}，树数{tree['trees']}，学习率{fmt(t['learning_rate'], 6)}，最大深度{t['max_depth']}，叶节点数{t['num_leaves']}，最小叶节点样本数{t['min_child_samples']}，L2正则{fmt(t['reg_lambda'], 6)}。",
            "",
        ]
    lines += [
        "## 三种规格的24周平均表现",
        "",
        "| 规格 | 计数对数评分↑ | MAE↓ | RMSE↓ | AP↑ | 高风险Brier↓ | 95%区间覆盖率 | 平均区间宽度 | Top17累计命中/408 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in models:
        row = mean.loc[name]
        lines.append(
            f"| {name} | {fmt(row.mean_log_score, 6)} | {fmt(row.MAE_density, 6)} | "
            f"{fmt(row.RMSE_density, 6)} | {fmt(row.AP_high_risk, 6)} | "
            f"{fmt(row.high_risk_brier, 6)} | {fmt(row.interval_coverage * 100, 2)}% | "
            f"{fmt(row.interval_width_density, 6)} | {int(hit[name])}/408 |"
        )
    lines += [
        "",
        f"S2相对S1的MAE降低{fmt(mae_gain, 2)}%，RMSE降低{fmt(rmse_gain, 2)}%；计数对数评分在{s2_better_s1}/24周更高；固定408个筛查名额增加{int(hit['A-S2']-hit['A-S1'])}次命中。S1相对S0在{s1_better_s0}/24周取得更高的计数对数评分。",
        "",
        "## 逐起点状态选择",
        "",
        "状态参数每个预测起点分别校准。S2的选择频数为：",
        "",
        "| ρ | q | 起点数 |",
        "|---:|---:|---:|",
    ]
    for item in state.itertuples(index=False):
        lines.append(f"| {fmt(item.rho, 6)} | {fmt(item.q, 6)} | {item.origins} |")
    selected_rho = params.loc[params.model_name.eq("A-S2"), "rho"].to_numpy(float)
    positive_rho = selected_rho[selected_rho > 0]
    if len(positive_rho):
        half_lives = np.array([math.log(.5) / math.log(value) for value in positive_rho])
        if np.allclose(half_lives, half_lives[0]):
            lines += ["", f"在无新观测修正的条件下，选中ρ对应的状态记忆半衰期为{half_lives[0]:.2f}周；实际预测每周继续接收事故并更新状态。"]
        else:
            lines += ["", f"在无新观测修正的条件下，选中ρ对应的状态记忆半衰期介于{half_lives.min():.2f}至{half_lives.max():.2f}周；实际预测每周继续更新状态。"]
    lines += ["", "S1的q选择频数为：", "", "| q | 起点数 |", "|---:|---:|"]
    for item in s1_state.itertuples(index=False):
        lines.append(f"| {fmt(item.q, 6)} | {item.origins} |")
    if {"rho_at_upper", "q_at_boundary"}.issubset(params.columns):
        s2_upper = int(params.loc[params.model_name.eq("A-S2"), "rho_at_upper"].sum())
        s1_q_edge = int(params.loc[params.model_name.eq("A-S1"), "q_at_boundary"].sum())
        lines += ["", f"S2的ρ在候选上界出现{s2_upper}/24次；S1的q落在候选边界{s1_q_edge}/24次。"]
    week48_s2 = weekly.loc[weekly.week.eq(48) & weekly.model_name.eq("A-S2")].iloc[0]
    lines += [
        "",
        "## 第48周的固定名额筛查",
        "",
        f"S2按超阈概率从170条街道选择17条，命中{week48_hit}条、误报{17-week48_hit}条；本周MAE为{fmt(week48_s2.MAE_density, 6)}，RMSE为{fmt(week48_s2.RMSE_density, 6)}，AP为{fmt(week48_s2.AP_high_risk, 6)}。完整排序与实际命中见`week_48_A-S2_ranked.csv`。",
        "",
    ]
    if old_folder:
        old_weekly = pd.read_csv(old_folder / "weekly_metrics.csv")
        old_s2 = old_weekly.loc[old_weekly.model_name.eq("A-S2")]
        if len(old_s2) != 24:
            raise ValueError("Old comparison must have 24 S2 origins")
        old_mean = old_s2.mean(numeric_only=True)
        old_hit = int(old_s2.true_positive_count.sum())
        lines += [
            "## 与原周位移方案比较",
            "",
            f"原方案S2的平均对数评分{fmt(old_mean.mean_log_score, 6)}、MAE {fmt(old_mean.MAE_density, 6)}、RMSE {fmt(old_mean.RMSE_density, 6)}、Top17命中{old_hit}/408；月末信息集重寻优后分别为{fmt(s2.mean_log_score, 6)}、{fmt(s2.MAE_density, 6)}、{fmt(s2.RMSE_density, 6)}和{int(hit['A-S2'])}/408。两套结果对应不同的信息集和重新选择的模型配置。",
            "",
        ]
    lines += [
        "## 结果解释",
        "",
        "S0—S1检验额外潜在波动的概率表达，S1—S2检验在同一结构树上递推本地状态的增量。街道的状态轨迹不同，共享的ρ和q只规定传播规则。与常规本地滞后特征模型的优劣仍需单独比较。",
        "",
        "`development_predictions.csv`用于逐街道误差、状态轨迹和风险反转分析；`development_parameters.csv`记录逐起点校准；`weekly_metrics.csv`支持逐期配对；`candidate_mean_scores.csv`与`selected_tree.json`记录树参数选择。",
        "",
    ]
    (folder / "asof_tpe_results_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "folder": str(folder), "S2_hits": int(hit["A-S2"]), "S1_hits": int(hit["A-S1"]),
        "S2_better_log_weeks": s2_better_s1, "week48_hits": week48_hit,
        "MAE_reduction_percent": mae_gain, "RMSE_reduction_percent": rmse_gain,
    }, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--old-folder", type=Path)
    args = parser.parse_args()
    run(args.folder, args.old_folder)
