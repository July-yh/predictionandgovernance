"""Compare the completed local-lag tree with the completed state model."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def analyze(selected: Path, competitor: Path) -> dict:
    a = pd.read_csv(selected / "weekly_metrics.csv").query('model_name == "A-S2"')
    b = pd.read_csv(competitor / "weekly_metrics.csv").query('model_name == "B-S1"')
    pa = pd.read_csv(selected / "development_predictions.csv").query('model_name == "A-S2"')
    pb = pd.read_csv(competitor / "development_predictions.csv")
    params = pd.read_csv(competitor / "development_parameters.csv")
    assert len(a) == len(b) == 24 and len(pa) == len(pb) == 4080
    assert pa.groupby("week").size().eq(170).all()
    assert pb.groupby("week").size().eq(170).all()
    assert params.rho.eq(0).all() and len(params) == 24
    paired = a.merge(b, on="week", suffixes=("_state", "_lag"), validate="one_to_one")
    metrics = ["mean_log_score", "MAE_density", "RMSE_density", "AP_high_risk",
               "high_risk_brier", "Precision_Top10"]
    summary = {
        "A-S2": {key: float(a[key].mean()) for key in metrics},
        "B-S1": {key: float(b[key].mean()) for key in metrics},
    }
    hits = {"A-S2": int(a.true_positive_count.sum()),
            "B-S1": int(b.true_positive_count.sum())}
    weeks_better = {
        "log_score": int((paired.mean_log_score_state > paired.mean_log_score_lag).sum()),
        "MAE": int((paired.MAE_density_state < paired.MAE_density_lag).sum()),
        "RMSE": int((paired.RMSE_density_state < paired.RMSE_density_lag).sum()),
        "AP": int((paired.AP_high_risk_state > paired.AP_high_risk_lag).sum()),
    }
    for name, frame in (("A-S2", pa), ("B-S1", pb)):
        for _, week in frame.groupby("week"):
            top = week.sort_values("high_risk_probability", ascending=False).head(17)
            assert len(top) == 17
        assert hits[name] == int(frame.groupby("week").apply(
            lambda week: (week.sort_values("high_risk_probability", ascending=False)
                          .head(17).risk_true >= week.high_risk_threshold.iloc[0]).sum(),
            include_groups=False,
        ).sum())
    reduction_mae = (summary["B-S1"]["MAE_density"] - summary["A-S2"]["MAE_density"]) / summary["B-S1"]["MAE_density"] * 100
    reduction_rmse = (summary["B-S1"]["RMSE_density"] - summary["A-S2"]["RMSE_density"]) / summary["B-S1"]["RMSE_density"] * 100
    lines = [
        "# 本地事故历史的两种使用路径：递推状态与直接滞后特征",
        "",
        "两组模型采用相同的月末信息集、事故阈值、预测起点和树超参数。A-S2使用19项条件输入与本地AR(1)状态；B-S1将本地上一周事故密度及此前4周均值加入21项输入树，计数层设ρ=0并逐起点校准q。B的树重新训练，A、B不是同一棵树。",
        "",
        "| 模型 | 对数评分↑ | MAE↓ | RMSE↓ | AP↑ | 高风险Brier↓ | Top17命中/408 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("A-S2", "B-S1"):
        row = summary[name]
        lines.append(f"| {name} | {row['mean_log_score']:.6f} | {row['MAE_density']:.6f} | "
                     f"{row['RMSE_density']:.6f} | {row['AP_high_risk']:.6f} | "
                     f"{row['high_risk_brier']:.6f} | {hits[name]}/408 |")
    lines += [
        "",
        f"A-S2较B-S1的MAE降低{reduction_mae:.2f}%，RMSE降低{reduction_rmse:.2f}%；"
        f"24周中对数评分更高{weeks_better['log_score']}周，MAE更低{weeks_better['MAE']}周，"
        f"RMSE更低{weeks_better['RMSE']}周，AP更高{weeks_better['AP']}周；"
        f"相同408个筛查名额多命中{hits['A-S2'] - hits['B-S1']}次。",
        "",
        "这一比较直接检验两种本地历史使用路径。两者共用从A-S2搜索得到的树超参数；B-S1没有单独TPE寻优，故结论对应共同树复杂度条件下的比较。",
        "",
        "逐周配对结果来自两目录的`weekly_metrics.csv`；逐街道排名可从各自`development_predictions.csv`重建。",
        "",
    ]
    (competitor / "lag_competitor_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    return {"summary": summary, "hits": hits, "weeks_better": weeks_better,
            "MAE_reduction_percent": reduction_mae, "RMSE_reduction_percent": reduction_rmse}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selected", type=Path)
    parser.add_argument("competitor", type=Path)
    print(analyze(**vars(parser.parse_args())))
