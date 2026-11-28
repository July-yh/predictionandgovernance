# 电动汽车事故风险预测与差异化治理

Electric Vehicle Crash Risk Forecasting and Targeted Safety Interventions

本项目用 Tweedie 梯度提升状态空间模型（TGB-SSM）预测街道周度事故风险。LightGBM 学习条件风险基线，状态空间模块利用历史事故证据进行递推更新。逐周滚动评估覆盖点预测、风险概率和固定筛查名额下的重点街道排序。

## 核心代码

| 文件 | 用途 |
| --- | --- |
| [run_asof_tpe.py](02_code/run_asof_tpe.py) | 月末信息集实验入口，执行调参、滚动预测并导出结果 |
| [asof_monthly_features.py](02_code/asof_monthly_features.py) | 用最近已结算月份、已知历史值和目标周天气预报构造预测特征 |
| [dynamic_tweedie_state_space.py](02_code/dynamic_tweedie_state_space.py) | 实现 Tweedie-LightGBM、状态递推和滚动评估 |
| [tgb_parameter_search.py](02_code/tgb_parameter_search.py) | 搜索树模型超参数，并为入围配置细化状态参数 |

## 运行

将有权使用的街道周面板和共同边界邻接表分别放入 `03_data/Beijing_area_risk_corrected.xlsx` 和 `03_data/street_adjacency_edges.csv`。文件也可用 `--data` 和 `--edges` 指定。每次实验须使用新的输出目录。

```sh
python -m pip install -r requirements.txt
python 02_code/run_asof_tpe.py --trials 24 --workers 3 --output runs/asof_tpe
```

完整实证复算需要上述研究输入。
