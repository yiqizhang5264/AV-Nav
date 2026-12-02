# 证据索引

服务器根目录为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/`。下列路径均相对该目录。索引中的 `stdout_path`、`image_dir`、`video_path` 和数据集文件为绝对路径，可以直接回查原件。

| 结论或问题 | 首选证据 | 复核方式 |
|---|---|---|
| 2000 个身份与两来源、四段中断、710 个视频 | `validation_02/audit.json`、`data/episode_master_index.csv`、`data_integrity_report.md` | 检查 audit_ok、各分片哈希、累计成功率、具名失败、start_yaw、原图编号、视频 manifest 行及容器帧数 |
| 实际启动覆盖参数和历史版本 | `evidence/hydra_launch_index.json`、`evidence/runtime_02/config_summary.json`、每行 `suite_manifest_path` 和 `provenance_path` | 12 个有效 attempt 各唯一对应一套 Hydra overrides、config；按开始时间与分片查 stderr 的 YAML 起止行 |
| 两个源码根目录的异同与权重 | `evidence/source_audit_v2.json`、`upstream_reference.json`、`baseline_version_audit.md`、`evidence/policy_environment_at_audit.json` | 原始 SHA、LF、整个 Python AST、历史补丁和 7 个资源哈希分开核对 |
| 发布算法的地图、观测、选点、楼梯、停止和 logger | `system_analysis.md`、固定提交、论文 §3 与附录 | 公式、实现分支与源码行号并列；CPU 探针可单独复算发布规划器算术 |
| 日志事件可观测性及主要反证 | `failure_taxonomy.md`、`diagnostic_experiment_plan.md`、`failure_statistics.md` | 固定观察单位、证据分级、反例、重放所需特权数据 |
| 9 对小样本及读图记录 | `diagnostics/manifest_pilot_dec01/video_pilot.csv`、`diagnostics/paired_03/matches.jsonl`、`diagnostics/offline_visual_review.md` | 原抽样种子、每个视频抽取序号、同场景类别版本、匹配距离差 |
| 视频与原图抽查 | `diagnostics/media_alignment_02/{summary.json,media_alignment.jsonl}` | 首中末 27 个失败画面与同片错序对照、27 张成功 JPG 解码 |
| 厕所 ep16 的动作与距离 | 主套件 `worker_gpu2_v2_idx218/shards/0650_0850/attempt_001/stdout.log` 第 188959–189003、189745–189751 行；原图目录 80 | 101、102、104 的目标状态及接近楼梯；187 的策略停止距离、实际动作和 Habitat 终态 |
| 全量可观测信号、探索性统计 | `diagnostics/screen_02/endpoint_observations.csv`、`aggregates/scene_contrast.json`、`aggregates/group_statistics.csv`、`evidence/runtime_02/episode_parser_events.csv` | 同一程序处理两组；按 UID、行号和分层共同支持范围复查 |
| 阶段进度与下一轮准入 | `RESEARCH_PROGRESS.md`、`DECISION_LOG.md`、`research_plan.md` | 保留回放、配对、独立场景和昂贵实验授权边界 |
| 末次决策前 15 个协议停车机会及 6 对校准窗口 | `diagnostics/last_opportunity_01/windows.csv`、`diagnostics/decision_pilot_01/pilot.csv`、`diagnostics/decision_review_01/reviewer/worksheet.csv`、`decision_review.md` | 使用距离增量还原动作前位置的合法视点距离；先分开判断目标外观与叠加线索，再揭示模式、成败和原始日志 |
