# 电动汽车事故风险预测与差异化治理

Electric Vehicle Crash Risk Forecasting and Targeted Safety Interventions

本项目用 Tweedie 梯度提升状态空间模型（TGB-SSM）预测街道周度事故风险。LightGBM 学习条件风险基线，状态空间模块利用本地历史事故证据进行递推更新。逐周滚动评估覆盖点预测、风险概率及筛查结果。

## 月末信息集

[asof_monthly_features.py](02_code/asof_monthly_features.py) 构造预测时点的特征。月度运行指标取最近已结算月份，拥堵和邻域风险取时点已知的历史值，天气输入取目标周可获得的预报。预测表用于评估有限筛查名额下的重点街道排序。

有权使用研究数据时，将街道周面板和共同边界邻接表分别放在 `03_data/Beijing_area_risk_corrected.xlsx` 与 `03_data/street_adjacency_edges.csv`。也可通过 `--data` 和 `--edges` 传入其他位置的同口径文件。所需字段由 [DataAudit](02_code/dynamic_tweedie_state_space.py) 校验。

```sh
python -m pip install -r requirements.txt
python 02_code/run_asof_tpe.py --trials 24 --workers 3 --output runs/asof_tpe
python 02_code/verify_asof_full_run.py runs/asof_tpe
python 02_code/run_asof_lag_competitor.py --selected-root runs/asof_tpe --workers 3 --output runs/lag_competitor
```

为每次实验选用新的输出目录。固定配置的敏感性分析见 [run_asof_sensitivity.py](02_code/run_asof_sensitivity.py)。`run_selected_model.py` 等回放脚本对应较早的周位移方案，依赖原归档中的配置及缓存。

## 测试与数据

```sh
python -m unittest discover -s 02_code -p "test_*.py"
```

仓库提供实现、分析脚本和测试。研究数据、历史预测、模型缓存与论文草稿由研究团队本地管理，完整实证复算需要获得相应数据。
