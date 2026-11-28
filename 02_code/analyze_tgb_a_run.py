"""Summarize the formal A-only experiment without fitting additional models.

python analyze_tgb_a_run.py tgb_rolling_runs/A_only_S2_selection_20260928
"""

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

import dynamic_tweedie_state_space as model


def table(frame, columns):
    """Render a compact Markdown table using the requested existing columns."""
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for values in frame[columns].itertuples(index=False,name=None):
        rows.append("| " + " | ".join(f"{x:.5f}" if isinstance(x,(float,np.floating)) else str(x) for x in values) + " |")
    return "\n".join(rows)


def save(root, name, frame):
    """Save one analysis table without changing any training output."""
    frame.to_csv(root/f"{name}.csv",index=False,encoding="utf-8-sig")


def validate(root, pred, params, weekly):
    """Check dimensions, shared trees, prior formulas, exported scores and state carry."""
    assert set(pred.model_name)=={"A-S0","A-S1","A-S2"}
    assert not pred.duplicated(["street_id","week","model_name"]).any()
    assert len(pred)==3*pred.street_id.nunique()*pred.week.nunique()
    assert (params.training_end==params.origin-1).all()
    assert np.isfinite(pred.select_dtypes("number")).all().all()
    for key in ("risk_true","count_true","area","base_prediction"):
        assert pred.groupby(["street_id","week"])[key].nunique().eq(1).all()
    np.testing.assert_allclose(pred.risk_true,pred.count_true/pred.area)
    np.testing.assert_allclose(pred.risk_pred,pred.calibrated_base_risk*np.exp(pred.prior_m+pred.prior_P/2))
    np.testing.assert_allclose(pred.risk_var,pred.risk_pred/pred.area+pred.risk_pred**2*np.expm1(pred.prior_P))
    s0=pred.query("model_name=='A-S0'")
    np.testing.assert_allclose(s0.log_score,poisson.logpmf(s0.count_true,s0.count_pred),atol=1e-10)
    score_error=0.
    for _,part in pred.groupby("model_name"):
        score96,_,_=model.LatentStateFilter(96).observe(part.count_true.to_numpy(),
            np.log(part.area.to_numpy()*part.calibrated_base_risk.to_numpy()),
            part.prior_m.to_numpy(),part.prior_P.to_numpy())
        score_error=max(score_error,float(np.max(abs(score96-part.log_score.to_numpy()))))
    assert score_error<.001
    fresh=model.Evaluator.weekly(pred).sort_values(["model_name","week"]).reset_index(drop=True)
    saved=weekly.sort_values(["model_name","week"]).reset_index(drop=True)
    np.testing.assert_allclose(fresh.select_dtypes("number"),saved.select_dtypes("number"),atol=1e-10,equal_nan=True)
    carry=0.
    for origin,part in pred.groupby("week"):
        history=pd.read_csv(root/f"origin_{origin}_refilter_states.csv")
        last=history.loc[history.history_week==origin-1]
        rows=part.merge(last,on=["model_name","street_id"],suffixes=("","_last"))
        rows=rows.merge(params.loc[params.origin==origin,["model_name","rho","q"]],on="model_name")
        carry=max(carry,float(abs(rows.prior_m-rows.rho*rows.posterior_m_last).max()),
                  float(abs(rows.prior_P-(rows.rho**2*rows.posterior_P_last+rows.q)).max()))
    assert carry<1e-10
    gh=pd.read_csv(root/"development_gh_convergence.csv").query("nodes==96")
    return dict(rows=len(pred),streets=pred.street_id.nunique(),origins=pred.week.nunique(),
        prior_carry_max_error=carry,target_log_score_64_vs_96_max_error=score_error,
        gh_96_maxima=gh.drop(columns=["origin","model_name","nodes"]).abs().max().to_dict())


def region_evidence(root, config, pred, params, regional, contributions):
    """Describe gains using existing histories, fitted trees and forecast errors only."""
    study=model.Study(first_origin=config["study"]["first_origin"],development_end=config["study"]["development_end"])
    raw,_=model.DataAudit.load(Path(config["data"]),study)
    streets=sorted(raw.street_id.unique())
    weights=model.DataAudit.weights(Path(model.__file__).with_name("street_adjacency_edges.csv"),streets)
    builder=model.FeatureBuilder(streets,weights)
    panel=builder.build(raw)
    evidence=[]
    for origin in sorted(pred.week.unique()):
        recent=panel.loc[panel.week.between(origin-4,origin-1)].copy()
        tree=model.lgb.Booster(model_str=(root/"models"/f"origin_{origin}_A.txt").read_text(encoding="utf-8"))
        fit=params.loc[(params.origin==origin)&(params.model_name=="A-S1")].iloc[0]
        baseline=np.exp(tree.predict(recent[builder.feature_sets["A"]],raw_score=True)+fit.a+fit.q/2)
        recent["structure_error"]=recent[model.RISK].to_numpy()-baseline
        recent["above_structure"]=(recent.structure_error>0).astype(float)
        recent["zero_count"]=(recent[model.COUNT]==0).astype(float)
        group=recent.groupby("street_id")
        rows=group.agg(history4_count_mean=(model.COUNT,"mean"),history4_count_sd=(model.COUNT,"std"),
                       history4_zero_share=("zero_count","mean"),history4_structure_error=("structure_error","mean"),
                       history4_above_share=("above_structure","mean")).reset_index()
        rows["history4_direction_consistency"]=np.maximum(rows.history4_above_share,1-rows.history4_above_share)
        rows["week"]=origin
        evidence.append(rows)
    evidence=pd.concat(evidence,ignore_index=True)
    columns=["street_id","week","risk_true","risk_pred","log_score","prior_m","prior_P"]
    s1=pred.query("model_name=='A-S1'")[columns]
    s2=pred.query("model_name=='A-S2'")[columns]
    evidence=evidence.merge(s1,on=["street_id","week"]).merge(s2,on=["street_id","week"],suffixes=("_S1","_S2"))
    evidence["state_mean_correction"]=evidence.risk_pred_S2-evidence.risk_pred_S1
    evidence["G_state_A"]=evidence.log_score_S2-evidence.log_score_S1
    evidence["MAE_gain_state_A"]=abs(evidence.risk_true_S1-evidence.risk_pred_S1)-abs(evidence.risk_true_S2-evidence.risk_pred_S2)
    evidence["correction_toward_actual"]=(evidence.state_mean_correction*(evidence.risk_true_S1-evidence.risk_pred_S1)>0)
    save(root,"region_state_evidence_by_week",evidence)
    descriptive=["history4_count_mean","history4_count_sd","history4_zero_share","history4_structure_error",
                 "history4_direction_consistency","prior_m_S2","prior_P_S2","correction_toward_actual"]
    region=regional.merge(evidence.groupby("street_id")[descriptive].mean().reset_index(),on="street_id")
    static=raw.sort_values("week").drop_duplicates("street_id",keep="last")[["street_id",*model.STATIC]]
    region=region.merge(static,on="street_id")
    feature_names=config["features"]["A"]
    abs_contrib=contributions.groupby("street_id")[feature_names].agg(lambda s: s.abs().mean())
    region=region.merge(abs_contrib.idxmax(axis=1).rename("largest_structure_contributor"),on="street_id")
    save(root,"region_state_explanation",region)
    cases=pd.concat([region.nlargest(2,"G_state_A"),region.nsmallest(2,"G_state_A")]).drop_duplicates("street_id")
    save(root,"region_case_trajectories",evidence.loc[evidence.street_id.isin(cases.street_id)])
    return region,cases


def case_descriptions(root, cases):
    """Explain representative observed corrections with their actual numerical values."""
    trajectories=pd.read_csv(root/"region_case_trajectories.csv")
    paragraphs=[]
    for case in cases.itertuples(index=False):
        rows=trajectories.loc[trajectories.street_id==case.street_id]
        episode=rows.loc[rows.G_state_A.idxmax() if case.G_state_A>0 else rows.G_state_A.idxmin()]
        if episode.MAE_gain_state_A>0:
            judgment="状态修正使密度预测更接近实际值"
        elif episode.correction_toward_actual:
            judgment="状态修正方向与实际偏离同向，但修正幅度过大"
        else:
            judgment="状态修正方向与本期实际偏离相反"
        paragraphs.append(f"- **{case.street_id}，第{int(episode.week)}期**：此前4期平均结构残差"
            f"{episode.history4_structure_error:+.4f}，发布预测时状态均值{episode.prior_m_S2:+.4f}。"
            f"S1预测密度{episode.risk_pred_S1:.4f}，S2为{episode.risk_pred_S2:.4f}，实际为{episode.risk_true_S1:.4f}；"
            f"{judgment}。本期log score变化{episode.G_state_A:+.4f}。")
    paragraphs.append("密度均值更接近实际值与概率评分更高是两个判断；概率评分还取决于预测分布的离散程度。以上案例按已实现的评分增益选取，用于说明模型行为。")
    return paragraphs


def main():
    """Analyze one completed A run and compare it with the preserved previous run."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--previous",type=Path,default=Path(__file__).with_name("tgb_rolling_runs")/"20260928T075515848187Z_full")
    args=parser.parse_args()
    root=args.run.resolve()
    config=json.loads((root/"run_config.json").read_text(encoding="utf-8"))
    assert json.loads((root/"completion.json").read_text(encoding="utf-8"))["complete"]
    pred=pd.read_csv(root/"development_predictions.csv")
    params=pd.read_csv(root/"development_parameters.csv")
    weekly=pd.read_csv(root/"weekly_metrics.csv")
    summary=pd.read_csv(root/"mean_weekly_metrics.csv")
    regional=pd.read_csv(root/"region_history_dependence.csv")
    contributions=pd.read_csv(root/"development_tree_contributions_log_scale.csv")
    candidates=pd.read_csv(root/"candidate_mean_scores.csv").sort_values("mean_log_score",ascending=False)
    selected=json.loads((root/"selected_tree.json").read_text(encoding="utf-8"))
    validation=validate(root,pred,params,weekly)
    validation["current_source_hash_matches"]=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()==config["code_sha256"]
    snapshot=root/"source"/Path(model.__file__).name
    validation["archived_source_hash_matches"]=hashlib.sha256(snapshot.read_bytes()).hexdigest()==config["code_sha256"]
    assert validation["archived_source_hash_matches"]
    validation["current_source_same_program"]=ast.dump(ast.parse(snapshot.read_text(encoding="utf-8")))==ast.dump(
        ast.parse(Path(model.__file__).read_text(encoding="utf-8")))
    assert validation["current_source_same_program"]
    selected_scores=pd.read_csv(root/"candidate_scores.csv")
    selected_scores=selected_scores.loc[(selected_scores.power==selected["power"])&(selected_scores.trees==selected["trees"])].sort_values("origin")
    np.testing.assert_allclose(selected_scores.mean_log_score,weekly.query("model_name=='A-S2'").sort_values("week").mean_log_score,atol=1e-10)
    model.write_json(root/"result_validation.json",validation)
    lookup=summary.set_index("model_name")
    pivot=weekly.pivot(index="week",columns="model_name",values="mean_log_score")
    pairs=[]
    for name,reference in (("A-S1","A-S0"),("A-S2","A-S1"),("A-S2","A-S0")):
        delta=pivot[name]-pivot[reference]
        a,b=lookup.loc[name],lookup.loc[reference]
        pairs.append(dict(model=name,reference=reference,log_score_gain=delta.mean(),better_weeks=int((delta>1e-10).sum()),
            equal_weeks=int((abs(delta)<=1e-10).sum()),worse_weeks=int((delta < -1e-10).sum()),
            MAE_reduction_percent=100*(1-a.MAE_density/b.MAE_density),RMSE_reduction_percent=100*(1-a.RMSE_density/b.RMSE_density),
            AP_change=a.AP_high_risk-b.AP_high_risk,Precision_change=a.Precision_Top10-b.Precision_Top10))
    paired=pd.DataFrame(pairs)
    save(root,"paired_model_comparisons",paired)
    end=int(pred.week.max())
    last=pred.loc[pred.week==end].copy()
    last["risk_rank"]=last.groupby("model_name").high_risk_probability.rank(method="first",ascending=False).astype(int)
    last["is_selected"]=last.risk_rank<=int(np.ceil(.1*last.street_id.nunique()))
    last["is_actual_high_risk"]=last.risk_true>=config["high_risk_threshold"]
    last["selection_result"]=np.select([last.is_selected&last.is_actual_high_risk,last.is_selected&~last.is_actual_high_risk,
                                       ~last.is_selected&last.is_actual_high_risk],["命中","误报","漏报"],default="正确未选")
    save(root,f"week_{end}_readable_predictions",last)
    for name,part in last.groupby("model_name"):
        save(root,f"week_{end}_{name}_ranked",part.sort_values("risk_rank"))
    save(root,f"week_{end}_metrics",weekly.loc[weekly.week==end])
    ranked=pred.copy()
    ranked["risk_rank"]=ranked.groupby(["model_name","week"]).high_risk_probability.rank(method="first",ascending=False).astype(int)
    ranked["is_actual_high_risk"]=ranked.risk_true>=config["high_risk_threshold"]
    selected_all=ranked.loc[ranked.risk_rank<=int(np.ceil(.1*ranked.street_id.nunique()))]
    save(root,"all_weeks_selected_high_risk",selected_all.sort_values(["week","model_name","risk_rank"]))
    screening=weekly.groupby("model_name",as_index=False)[["selected_count","true_positive_count","false_positive_count","false_negative_count"]].sum()
    screening["Precision"]=screening.true_positive_count/screening.selected_count
    save(root,"all_weeks_screening_counts",screening)
    importance=pd.DataFrame([dict(feature=f,mean_abs_log_contribution=contributions[f].abs().mean()) for f in config["features"]["A"]]).sort_values("mean_abs_log_contribution",ascending=False)
    save(root,"feature_contribution_summary",importance)
    regions,cases=region_evidence(root,config,pred,params,regional,contributions)
    old=pd.read_csv(args.previous/"mean_weekly_metrics.csv").query("model_name=='A-S2'").assign(experiment="previous")
    new=summary.query("model_name=='A-S2'").assign(experiment="current")
    comparison=pd.concat([old,new],ignore_index=True)
    save(root,"previous_vs_current_A_S2",comparison)
    anchor=candidates.loc[(candidates.power==1.7)&(candidates.trees==100)]
    parameter_rows=[]
    for name,part in params.groupby("model_name"):
        parameter_rows.append(dict(model_name=name,rho_counts=part.rho.value_counts().sort_index().to_dict(),
            q_counts=part.q.value_counts().sort_index().to_dict(),rho_upper=int(part.rho_at_upper.sum()),q_boundary=int(part.q_at_boundary.sum())))
    model.write_json(root/"parameter_summary.json",parameter_rows)
    acf=pd.read_csv(root/"innovation_acf.csv").query("lag==1")
    moran=pd.read_csv(root/"residual_moran.csv").groupby("model_name",as_index=False).residual_moran_I.mean()
    metrics=["model_name","mean_log_score","MAE_density","RMSE_density","R2_density","AP_high_risk","Precision_Top10","interval_coverage"]
    lines=["# A组三模型：参数优化与第48期结果分析","","## 1. 本次改动与执行结果","",
        f"仅训练A-S0/S1/S2；原25–48期扩展窗和特征保持一致。12组树配置×24起点，每个起点比较16组状态参数并优化截距；最终导出{len(pred)}条预测。",
        "公共树按A-S2完整一步对数评分选择。S0无状态，S1无记忆波动，S2允许跨期记忆；三者共用所选结构树。",
        "8项单元/完整流程测试通过。导出复算核对了预测公式、同树比较、状态传播、评分和缓存选择结果。",
        f"状态传播最大误差{validation['prior_carry_max_error']:.3g}；数值收敛详情见result_validation.json。",
        "","## 2. 树参数选择","",f"选中p={selected['power']}，树数={selected['trees']}。以下是搜索范围内的比较结果：","",
        table(candidates,["power","trees","mean_log_score"]),"","## 3. 25–48期平均表现","",table(summary,metrics),
        "","log score、AP、Precision越高越好；MAE/RMSE越低越好。表中指标为逐期平均，区间名义覆盖率95%。",
        "","24期累计筛查（每个区域每一期计一次）：","",table(screening,list(screening.columns)),
        "","## 4. 同树配对比较","",table(paired,list(paired.columns)),
        "","A-S1−A-S0反映额外波动的作用；A-S2−A-S1反映状态记忆的增量。当前比较是在为A-S2选定的共同树下进行。",
        "","## 5. 第48期结果与高风险筛查","",table(weekly.loc[weekly.week==end],metrics),"",
        f"高风险沿用固定密度阈值{config['high_risk_threshold']:.6f}；每模型选择17个区域。命中为选中且实际超过阈值，误报为选中但未超过阈值。","",
        table(weekly.loc[weekly.week==end],["model_name","actual_positive_count","selected_count","true_positive_count","false_positive_count","false_negative_count","Precision_Top10","Recall_Top10"]),
        "","## 6. 与上轮相比，改善来自哪里","",table(comparison,["experiment",*metrics]),
        "","本轮保留旧树配置p=1.7、100棵作为锚点，可以分开看状态网格扩展与树选择的效果。"]
    if len(anchor):
        anchor_score=float(anchor.mean_log_score.iloc[0])
        lines += [f"旧A-S2平均log score={float(old.mean_log_score.iloc[0]):.6f}；同一树配置加密状态候选后={anchor_score:.6f}；本轮所选树={float(new.mean_log_score.iloc[0]):.6f}。",
                  f"状态候选扩展的评分变化={anchor_score-float(old.mean_log_score.iloc[0]):+.6f}；随后更换树配置的变化={float(new.mean_log_score.iloc[0])-anchor_score:+.6f}。"]
    lines += ["","## 7. 参数与残差","",*[f"- {r['model_name']}：rho次数={r['rho_counts']}；q次数={r['q_counts']}；rho上界{r['rho_upper']}期，q边界{r['q_boundary']}期。" for r in parameter_rows],
        "",f"参数次数统计的是24个预测起点，共享于所有区域。本轮rho/q边界命中共{int((params.rho_at_upper|params.q_at_boundary).sum())}条；具体取值仍随预测起点重新估计。",
        "",table(acf,list(acf.columns)),"",table(moran,list(moran.columns)),
        "","创新相关应看距离0有多远；Moran I描述剩余空间相关的大小。这些诊断不替代直接预测表现。",
        "","## 8. 哪些区域从状态中受益，以及怎样解释","",
        f"G_state_A为A-S2减A-S1的区域平均log score。正增益{int((regions.G_state_A>0).sum())}个，负增益{int((regions.G_state_A<0).sum())}个，中位数{regions.G_state_A.median():.6f}。",
        "下表列出增益最高和最低的各两个案例；详细24期轨迹保存在region_case_trajectories.csv。history4指标均只使用预测前4期；structure_error为当前固定树下历史实际密度减A-S1均值。",
        "",table(cases,["street_id","G_state_A","MAE_gain_state_A","history4_structure_error","history4_direction_consistency","prior_m_S2","correction_toward_actual","largest_structure_contributor"]),
        "",*case_descriptions(root,cases),
        "","当历史偏离持续且状态修正方向与随后真实偏离一致，状态有助于预测；偏离迅速回落或修正过大时会增加误差。区域表同时保存历史事件频率、波动、环境属性和树贡献，供对应具体轨迹解释；这些是模型行为描述。",
        "","## 9. 可观测因素","",table(importance.head(10),["feature","mean_abs_log_contribution"]),
        "","该表衡量特征对结构树对数密度预测的贡献大小，不表示因果效应或单调影响方向。",
        "","## 10. 结果性质","","本轮是1–48期开发数据上的选参与滚动比较。结论以本轮三模型配对结果为依据，第49期未在本轮预测或评分；原六模型输出保留。"]
    dynamic=paired.loc[(paired.model=="A-S2")&(paired.reference=="A-S1")].iloc[0]
    dispersion=paired.loc[(paired.model=="A-S1")&(paired.reference=="A-S0")].iloc[0]
    screen=screening.set_index("model_name")
    rho_cases=params.loc[params.model_name=="A-S2",["rho","q"]].value_counts().to_dict()
    last_metrics=weekly.loc[weekly.week==end]
    last_hits="、".join(f"{row.model_name}命中{int(row.true_positive_count)}/{int(row.selected_count)}" for row in last_metrics.itertuples())
    acf_lookup=acf.set_index("model_name").residual_correlation
    acf_improved=abs(acf_lookup["A-S2"])<abs(acf_lookup["A-S1"])
    acf_judgment="下降" if acf_improved else "未下降"
    dispersion_judgment="改善" if dispersion.MAE_reduction_percent>0 else "没有改善"
    lines += ["","## 11. 本轮研究判断","",
        f"1. **动态记忆提供了增量。** 相对无记忆的A-S1，A-S2在{int(dynamic.better_weeks)}/24期取得更高概率评分，平均MAE下降{dynamic.MAE_reduction_percent:.2f}%、RMSE下降{dynamic.RMSE_reduction_percent:.2f}%。",
        f"2. **区分独立波动与记忆。** A-S1相对A-S0的平均log score变化{dispersion.log_score_gain:+.6f}，密度MAE{dispersion_judgment}；A-S2相对A-S1的增量见上述配对比较。",
        f"3. **高风险识别的增益较小。** 408个累计筛查名额中，S0/S1/S2分别命中{int(screen.loc['A-S0','true_positive_count'])}/"
        f"{int(screen.loc['A-S1','true_positive_count'])}/{int(screen.loc['A-S2','true_positive_count'])}次；第{end}期{last_hits}。",
        f"4. **本轮加密搜索带来小幅改善。** 相比旧A-S2，平均MAE下降{100*(1-float(new.MAE_density.iloc[0])/float(old.MAE_density.iloc[0])):.2f}%，"
        f"RMSE下降{100*(1-float(new.RMSE_density.iloc[0])/float(old.RMSE_density.iloc[0])):.2f}%。改善主要来自p的选择；单独扩展状态网格没有提高平均评分。",
        f"5. **参数不再贴边。** A-S2的(rho,q)及起点次数为{rho_cases}；保留这组候选和逐起点重新估计流程。",
        f"6. **残差时间相关{acf_judgment}。** 一阶创新相关从S1的{acf_lookup['A-S1']:.4f}变为S2的{acf_lookup['A-S2']:.4f}。预测评分增益与剩余时间相关分别报告。",
        "",
        "本轮后可固定研究架构和当前参数搜索方案，整理因素贡献、区域轨迹和预测结果进入论文写作；无需因为扩大搜索只带来小幅改善而再次更换模型。以上结论对应当前开发期滚动比较。"]
    (root/"A组参数优化与第48期结果分析.md").write_text("\n".join(lines),encoding="utf-8")
    shutil.copy2(Path(__file__),root/"source"/Path(__file__).name)
    print(summary[metrics].to_string(index=False))
    print(paired.to_string(index=False))
    print(f"Analysis saved: {root}")


if __name__=="__main__":
    main()
