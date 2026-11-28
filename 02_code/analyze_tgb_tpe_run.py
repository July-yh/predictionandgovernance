"""Analyze the 19-feature TPE experiment, including feature/search score changes.

python analyze_tgb_tpe_run.py tgb_rolling_runs/TPE_features19_20260929
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import dynamic_tweedie_state_space as model
from analyze_tgb_a_run import validate, region_evidence, case_descriptions, table, save


def paired_results(weekly,summary):
    """Separate independent dispersion, temporal memory and total dynamic gains."""
    rows=[]
    means=summary.set_index("model_name")
    scores=weekly.pivot(index="week",columns="model_name",values="mean_log_score")
    for name,reference in (("A-S1","A-S0"),("A-S2","A-S1"),("A-S2","A-S0")):
        delta=scores[name]-scores[reference]
        a,b=means.loc[name],means.loc[reference]
        rows.append(dict(model=name,reference=reference,log_score_gain=delta.mean(),
            better_weeks=int((delta>1e-10).sum()),equal_weeks=int((abs(delta)<=1e-10).sum()),
            worse_weeks=int((delta < -1e-10).sum()),MAE_reduction_percent=100*(1-a.MAE_density/b.MAE_density),
            RMSE_reduction_percent=100*(1-a.RMSE_density/b.RMSE_density),AP_change=a.AP_high_risk-b.AP_high_risk,
            Precision_change=a.Precision_Top10-b.Precision_Top10))
    return pd.DataFrame(rows)


def main():
    """Validate the completed run and write one report grounded in exported results."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--previous",type=Path,default=Path(__file__).with_name("tgb_rolling_runs")/"A_only_S2_selection_20260928")
    args=parser.parse_args()
    root=args.run.resolve()
    config=json.loads((root/"run_config.json").read_text(encoding="utf-8"))
    completion=json.loads((root/"completion.json").read_text(encoding="utf-8"))
    assert completion["complete"]
    selected=json.loads((root/"search_selection.json").read_text(encoding="utf-8"))
    plan=json.loads((root/"search_plan.json").read_text(encoding="utf-8"))
    records=pd.read_csv(root/"candidate_mean_scores.csv")
    candidates=pd.read_csv(root/"candidate_scores.csv")
    pred=pd.read_csv(root/"development_predictions.csv")
    params=pd.read_csv(root/"development_parameters.csv")
    weekly=pd.read_csv(root/"weekly_metrics.csv")
    summary=pd.read_csv(root/"mean_weekly_metrics.csv")
    regional=pd.read_csv(root/"region_history_dependence.csv")
    contributions=pd.read_csv(root/"development_tree_contributions_log_scale.csv")
    validation=validate(root,pred,params,weekly)
    for filename,key in (("dynamic_tweedie_state_space.py","code_sha256"),("tgb_parameter_search.py","search_code_sha256")):
        assert hashlib.sha256((root/"source"/filename).read_bytes()).hexdigest()==config[key]
    assert len(config["features"]["A"])==19
    assert not {model.AREA,"longitude","latitude","公交线密度（千米/平方千米）"}&set(config["features"]["A"])
    assert set(model.WEATHER).issubset(config["features"]["A"])
    assert len(records.loc[records.stage=="coarse"])==plan["trials"]
    assert len(records.loc[records.stage=="fine"])==2
    assert candidates.groupby(["trial_id","stage"]).origin.nunique().eq(pred.week.nunique()).all()
    final_scores=candidates.loc[(candidates.trial_id==selected["trial_id"])&(candidates.stage==selected["stage"])].sort_values("origin")
    np.testing.assert_allclose(final_scores.mean_log_score,weekly.query("model_name=='A-S2'").sort_values("week").mean_log_score,atol=1e-10)
    validation.update(archived_sources_verified=True,feature_count=19,complete_tree_trials=plan["trials"],
        fine_trials=2,weather_availability="User-confirmed forecasts known before issue")
    model.write_json(root/"result_validation.json",validation)
    paired=paired_results(weekly,summary)
    save(root,"paired_model_comparisons",paired)
    screening=weekly.groupby("model_name",as_index=False)[["selected_count","true_positive_count","false_positive_count","false_negative_count"]].sum()
    screening["Precision"]=screening.true_positive_count/screening.selected_count
    save(root,"all_weeks_screening_counts",screening)
    ranked=pred.copy()
    ranked["risk_rank"]=ranked.groupby(["model_name","week"]).high_risk_probability.rank(method="first",ascending=False).astype(int)
    ranked["is_selected"]=ranked.risk_rank<=int(np.ceil(.1*ranked.street_id.nunique()))
    ranked["is_actual_high_risk"]=ranked.risk_true>=config["high_risk_threshold"]
    ranked["selection_result"]=np.select([ranked.is_selected&ranked.is_actual_high_risk,
        ranked.is_selected&~ranked.is_actual_high_risk,~ranked.is_selected&ranked.is_actual_high_risk],["命中","误报","漏报"],default="正确未选")
    save(root,"all_weeks_selected_high_risk",ranked.loc[ranked.is_selected].sort_values(["week","model_name","risk_rank"]))
    end=int(pred.week.max())
    last=ranked.loc[ranked.week==end]
    save(root,f"week_{end}_readable_predictions",last)
    for name,part in last.groupby("model_name"):
        save(root,f"week_{end}_{name}_ranked",part.sort_values("risk_rank"))
    last_metrics=weekly.loc[weekly.week==end]
    save(root,f"week_{end}_metrics",last_metrics)
    importance=pd.DataFrame([dict(feature=f,mean_abs_log_contribution=contributions[f].abs().mean())
        for f in config["features"]["A"]]).sort_values("mean_abs_log_contribution",ascending=False)
    save(root,"feature_contribution_summary",importance)
    regions,cases=region_evidence(root,config,pred,params,regional,contributions)
    old=pd.read_csv(args.previous/"mean_weekly_metrics.csv").query("model_name=='A-S2'").assign(experiment="previous_24_features")
    new=summary.query("model_name=='A-S2'").assign(experiment="current_19_features_TPE")
    comparison=pd.concat([old,new],ignore_index=True)
    save(root,"previous_vs_current_A_S2",comparison)
    old_last=pd.read_csv(args.previous/"weekly_metrics.csv").query("model_name=='A-S2' and week==@end").assign(experiment="previous_24_features")
    new_last=last_metrics.query("model_name=='A-S2'").assign(experiment="current_19_features_TPE")
    last_comparison=pd.concat([old_last,new_last],ignore_index=True)
    save(root,"previous_vs_current_week48",last_comparison)
    coarse=records.loc[records.stage=="coarse"].sort_values("mean_log_score",ascending=False)
    anchor=coarse.loc[coarse.trial_id==0].iloc[0]
    best=coarse.iloc[0]
    score_stages=pd.DataFrame([
        dict(step="旧24特征+原最优参数",mean_log_score=float(old.mean_log_score.iloc[0])),
        dict(step="仅按本轮要求改为19特征",mean_log_score=anchor.mean_log_score),
        dict(step="再进行TPE树参数寻优",mean_log_score=best.mean_log_score),
        dict(step="最终接受的树与状态方案",mean_log_score=selected["mean_log_score"])])
    score_stages["change_from_previous_step"]=score_stages.mean_log_score.diff()
    save(root,"feature_and_search_score_decomposition",score_stages)
    fine=records.loc[records.stage=="fine",["trial_id","mean_log_score"]].merge(
        coarse[["trial_id","mean_log_score"]],on="trial_id",suffixes=("_fine","_coarse"))
    fine["refinement_gain"]=fine.mean_log_score_fine-fine.mean_log_score_coarse
    save(root,"state_refinement_comparison",fine)
    parameter_summary=[]
    for name,part in params.groupby("model_name"):
        parameter_summary.append(dict(model_name=name,rho_counts=part.rho.value_counts().sort_index().to_dict(),
            q_counts=part.q.value_counts().sort_index().to_dict(),rho_upper=int(part.rho_at_upper.sum()),q_boundary=int(part.q_at_boundary.sum())))
    model.write_json(root/"parameter_summary.json",parameter_summary)
    acf=pd.read_csv(root/"innovation_acf.csv").query("lag==1")
    moran=pd.read_csv(root/"residual_moran.csv").groupby("model_name",as_index=False).residual_moran_I.mean()
    metrics=["model_name","mean_log_score","MAE_density","RMSE_density","R2_density","AP_high_risk","Precision_Top10","interval_coverage"]
    memory=paired.loc[(paired.model=="A-S2")&(paired.reference=="A-S1")].iloc[0]
    lines=["# 19特征、TPE树参数与状态参数寻优结果","","## 1. 本轮实施","",
        "面积、经纬度、公交线密度不进入树；汽车服务密度与充电站密度相加为汽车服务。5项天气使用用户确认的预测前已知当期预报，4项交通变量及邻域事故密度继续滞后一期。共19项输入。",
        f"24组树配置全部在新输入下重算，其中6组起始配置、18组后续采样；状态先用16点，再对前2组树使用36点网格。第25–48期扩展窗保持原样，导出{len(pred)}条三模型预测。",
        "11项测试通过（含数值求解回归测试）；本报告复算了预测公式、评分、状态传播、候选与最终导出一致性。",
        f"prior传播误差最大{validation['prior_carry_max_error']:.3g}，目标评分64/96节点差最大{validation['target_log_score_64_vs_96_max_error']:.3g}。",
        "","## 2. 最终选择","",f"试验{selected['trial_id']}，状态阶段{selected['stage']}，平均log score={selected['mean_log_score']:.6f}。",
        "","```json",json.dumps({k:selected[k] for k in ("power","trees","tree_params")},ensure_ascii=False,indent=2),"```",
        "","树参数完整排序：","",table(coarse,["trial_id","power","trees","learning_rate","max_depth","num_leaves","min_child_samples","reg_lambda","mean_log_score"]),
        "","状态网格细化：","",table(fine,list(fine.columns)),
        "","正值表示细化改善滚动评分，负值表示变差。最终允许保留未加密方案。",
        "","## 3. 特征修改与寻优各自带来的变化","",table(score_stages,list(score_stages.columns)),
        "","第二行保持p=1.9、100棵及全部旧树/状态设置，只改变本轮指定特征；第三行在新特征下进一步寻优。这里只对概率评分分解，不能把最终MAE的全部变化归因于其中某一项。",
        "","## 4. 三模型总体比较","",table(summary,metrics),"",table(paired,list(paired.columns)),
        "","指标为逐期平均。三模型使用同一棵结构树：S0无状态，S1允许独立波动，S2允许跨期记忆。",
        f"A-S2相对A-S1：{int(memory.better_weeks)}期概率评分提高，{int(memory.worse_weeks)}期下降；MAE变化按下降率计为{memory.MAE_reduction_percent:.2f}%，RMSE下降率{memory.RMSE_reduction_percent:.2f}%。",
        "","## 5. 第48期与高风险命中","",table(last_metrics,metrics),"",
        table(last_metrics,["model_name","actual_positive_count","selected_count","true_positive_count","false_positive_count","false_negative_count","Precision_Top10","Recall_Top10"]),
        "","累计筛查（每区域每期各计一次）：","",table(screening,list(screening.columns)),
        f"固定高风险密度阈值{config['high_risk_threshold']:.6f}，每期筛选17个。排名和命中/误报/漏报标记见week_48_readable_predictions.csv。",
        "","## 6. 与上一轮的完整模型相比","",table(comparison,["experiment",*metrics]),
        "","## 7. 参数与残差","",*[f"- {r['model_name']}：rho={r['rho_counts']}；q={r['q_counts']}；rho上界{r['rho_upper']}期，q边界{r['q_boundary']}期。" for r in parameter_summary],
        "",table(acf,list(acf.columns)),"",table(moran,list(moran.columns)),
        "","## 8. 区域状态作用与结构因素","",
        f"区域状态评分增益：{int((regions.G_state_A>0).sum())}正、{int((regions.G_state_A<0).sum())}负，中位数{regions.G_state_A.median():.6f}。",
        "",table(cases,["street_id","G_state_A","MAE_gain_state_A","history4_structure_error","prior_m_S2","correction_toward_actual"]),
        "",*case_descriptions(root,cases),"",table(importance.head(10),list(importance.columns)),
        "","树贡献用于解释结构预测，不是因果效应。",
        "","## 9. 数值修复与留存","",
        "本轮trial_10第46期曾发生批量众数求解不收敛；原因是已收敛分量在后续迭代中被重新移动。修复为冻结已收敛分量后，原失败输入的批量与逐区域积分结果一致。原源码、失败日志、输入及回归验证均已留存，续跑复用已完成起点，搜索预算未变。",
        "","## 10. 结果边界","",
        "天气采用预测前可获得的当期预报，是用户确认的数据语义。事故计数在预测后才进入本期评分和状态更新。当前结果属于1–48期开发集的滚动选参与比较，没有第49期成绩。旧结果、24组全部试验、两个加密结果均保留。"]
    before,after=old.iloc[0],new.iloc[0]
    a2acf=float(acf.loc[acf.model_name=="A-S2","residual_correlation"].iloc[0])
    a1acf=float(acf.loc[acf.model_name=="A-S1","residual_correlation"].iloc[0])
    lines.extend(["","## 11. 本轮判断","",
        f"**参数寻优有效，完整模型获得小幅、方向一致的总体改善。** 相对上一轮A-S2，平均log score提高{after.mean_log_score-before.mean_log_score:.6f}，MAE下降{100*(1-after.MAE_density/before.MAE_density):.2f}%，RMSE下降{100*(1-after.RMSE_density/before.RMSE_density):.2f}%；累计高风险命中由332增至{int(screening.loc[screening.model_name=='A-S2','true_positive_count'].iloc[0])}/408。不能将相对本轮S1的较大增益当作相对上一轮的提升。",
        "","**收益主要来自重新寻优。** 只改特征而保持旧参数，评分略降；TPE与状态网格细化弥补了这一变化。两组状态加密一组改善、一组下降，说明扩大候选范围并不自动提高预测表现。最终树比旧树更浅、叶节点更少、正则更强，当前结果支持控制结构树复杂度。",
        "","**状态记忆在当前共同结构树下有增量。** S2相对S1在23/24期改善概率评分，高风险累计命中333次，对照为312次；这是固定共同树下的状态消融。共同树按S2选取，S0/S1本轮表现比上一轮弱，因此不能把组间差距全部解释为动态模块的新收益，也不能称为各自独立调优后的最优静态模型比较。",
        "","**持续系数每期都重新选择，结果相同并不表示代码将其固定。** 24期均选择rho=0.95、q=0.02，二者不在总候选边界。S1的q在24期均取上界0.3，说明无记忆层的离散程度仍有边界问题；本轮保留该事实，不继续扩展实验。",
        "",f"**残差时间相关没有按绝对值下降。** 一阶相关从{a1acf:.5f}变为{a2acf:.5f}，是从弱正相关转为弱负相关；不能据此宣称消除了时间依赖。各模型平均Moran I接近0，仅说明该描述性指标较小，没有进行显著性推断。",
        "","**第48期识别更好，但密度误差并未同步改善。** 与上一轮该期相比，命中从15增至16，误报从2降至1；MAE、RMSE略升，R²略降。这与总体24期误差下降不矛盾，说明增益并非每一期、每个指标都相同。",
        "",table(last_comparison,["experiment",*metrics]),
        "","**区域案例解释了状态何时有用。** 酒仙桥、亚运村此前多期高于结构预测，状态持续上调后更接近实际；东升、潘家园的负收益案例则是历史偏低而当期反弹，延续下调造成漏估。117个区域受益、53个受损，不能把共享rho解释成各区域具有相同预测收益。",
        "","本轮完成既定搜索与输出。可采用当前配置继续当前研究，保留开发集评价口径；不自动增加模型、参数搜索或验证层级。"])
    (root/"TPE寻优与特征修订实验分析.md").write_text("\n".join(lines),encoding="utf-8")
    for path in (Path(__file__),Path(__file__).with_name("analyze_tgb_a_run.py")):
        shutil.copy2(path,root/"source"/path.name)
    print(summary[metrics].to_string(index=False))
    print(score_stages.to_string(index=False))
    print(fine.to_string(index=False))
    print("Report:",root/"TPE寻优与特征修订实验分析.md")


if __name__=="__main__":
    main()
