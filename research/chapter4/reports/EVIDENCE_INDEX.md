# 第四章可复核证据索引

服务器结果前缀为 `/home/zyq/AV-Nav/runs/`。新章节入口为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/chapter4/`。每个自然运行目录下的 `identity.json`、`selected_live.json`、`launch.json`、`hydra/.hydra/config.yaml`、`worker.log`、`prefix.jsonl`、`draws.jsonl` 和 `final_result.txt` 分别绑定数据身份、真实任务选择、启动参数、有效配置、决策日志、传感器与动作、模型请求和终局。受限步数试验不进入自然终局效应估计。

| 证据 | 服务器相对路径或代码提交 | 可复核内容 |
|---|---|---|
| 样本隔离与版本 | `ch4_20261211_split/manifest.json`、`cohorts_v1/register.json`；`ch4_live_20261211_a/runtime_identity02.json` | 物理场景、源行与 SHA；部署 Python、感知权重、DINO 实际模块与 Qwen 快照。 |
| 模拟器干预 | `ch4_source_views_20261211_{b,c,d,e,f288,g60}/` | 逐场景、分片行、前缀及动作命令、到达状态、初末图像、掩码、曝光像素与真值绑定。各目录下的 `protocol.json` 与 `outcomes.jsonl` 为入口。 |
| 288 训练与 60 新开发的冻结模型 | `ch4_live_20261211_a/{fit288_paired_value.json,fit288_cross_fitted.json,fresh60_paired_value_scores.json,fresh60_paired_value_report.json}` | 观测机会的预测、选择、实际视觉端点、便宜对照及按场景分簇的不确定性。代码 `68ef454` 和 `495747c`。 |
| 实例关联与冻结确认器 | `ch4_20261211_split/qwen_m2_95e1225/`、`ch4_m3_qwen_bridge_20261211_a/`、`ch4_m3_expanded_review_20261212_a/`、`ch4_m3_cross_case_table_20261212_a/`、`ch4_m3_view_seed_stability_20261212_a/` | 掩码重合、合法身份、原判定／强制低分判定、原提示及三种子稳定性；部分重合和解析失败单列。 |
| 三臂自然终局 | `ch4_live_20261211_a/natural_fit01/`、`ch4_live_20261211_a/fit_supervisor01/natural_fit01_baseline_{direct,active}.json` | 完整主动策略、直接接近、原策略的真实 STOP、动作、SPL、路径、复核次数及首次分叉。代码 `b09f095`，配对审计 `2c55605`。 |
| 同一合法床被重复拒绝 | `ch4_natural_review_truth_01/` 和 `ch4_natural_view_bind_01/` | 自然 active 与 direct 的真实动作、RGB／深度／GPS／罗盘全程对齐；实际模型请求、同一掩码与合法实例逐次绑定。 |
| 观测历史与单次行动干预 | `ch4_live_20261211_a/camera_history_fit00/`、`single_decision_fit_*/` | 按相机观测历史消融 `fceeb00`；只在首个共同决策机会干预一次的三个分支 `2c55605`。结果以各分支 `record.json` 为准。 |
| 新开发床的五臂延续 | `ch4_live_20261211_a/qk_bed_view_oracle01/` | 以真实源 RGB 为触发器，实际执行预注册动作后继续原策略至终局。所选机位利用事后信息。代码 `7fb2357`。 |
| 2,000 集原始行为对照 | `ch4_live_20261211_a/historical_heading_audit01/{episodes.jsonl,summary.json}` | 按原日志逐步解析探索中的连续反向转头，保留持续时间与观察机会数，按场景、目标、源码及起点距离分层。代码 `aefb34a`。 |
| 前沿最佳朝向与实到姿态 | `ch4_20261211_split/frontier_pose_a8811d3/` | 原调试图位置、双面板航向读取、同预算反方向对照。扩展盲读 78 集，动态前沿重建代码 `b0445d0`。 |
