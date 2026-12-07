# 证据索引

2026-12-07 的 [92 集完整报告](named_review_20261207/研究分析报告.md) 可按 UID 定位每一条原文件、stdout 行、关键帧与动作分支。[文件身份](named_review_20261207/media_index.json) · [原动作与个体时段](named_review_20261207/trace/episodes.json.gz) · [真实视角与模型](named_review_20261207/semantic/observations.jsonl.gz) · [客户端输入干预](named_review_20261207/semantic/dino_pairs.jsonl.gz) · [撤销决策反事实](named_review_20261207/geometry/revocations.jsonl.gz)

服务器根目录为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/`。下列路径均相对该目录。索引中的 `stdout_path`、`image_dir`、`video_path` 和数据集文件为绝对路径，可以直接回查原件。

| 结论或问题 | 首选证据 | 复核方式 |
|---|---|---|
| 两段获批原版补录完整记录了 :81 t77–79 和 :52 t97–101 的候选撤销与空间门控 | `experiments/matched_handoff_prefix_20261203_01/arms/{ep81,ep52}/`、`diagnostics/matched_handoff_passive_points_01/` | 原始与当批动作逐项对齐，验证点云来源、首个合格命中、空间表面实例和身体至合法视点的测地距离。[逐臂报告](diagnostics/matched_handoff_appearance.md) |
| :83 t143 在同一现场状态独立恢复两次，原版的路线及右转动作都重现，决策后有一个绘图字段不同 | `experiments/same_decision_restore_20261203_01/arm/decision_restores.json`、`diagnostic_end.json`、`observer.jsonl` | 原程序先执行，比较 222 组前／后指纹、完整路线求解调用、局部目标与 144 个历史观测。[同状态决策核验](diagnostics/decision_restore_results.md) |
| t143 分别清零 RNN 或上一动作，使局部原策略由右转变成前进或左转 | `experiments/same_decision_restore_20261203_01/arm/pointnav_*.npz`、`diagnostics/pointnav_cpu_restore_01/report.json` | 两个独立 CPU 进程复算 5 份实际输入，分开记录 CPU 与 GPU 的动作、隐状态数值差。[表格与复现命令](diagnostics/pointnav_state_restore.md) |
| 原地图保存的不同语义状态可生成同一文件，坐标索引侧文件通过换槽和继续写入检验 | `diagnostics/semantic_checkpoint_01/mapper.json`、`diagnostics/semantic_sidecar_02/sidecar.json` | 部署原生 CFState 的非空／空图和四种负控。单个小图试验没有估算完整 GPU 地图复制成本。[地图与模拟器检查](diagnostics/native_state_restore.md) |
| 首次放行使目标导航持续一步；下一步出现真检测并写入 4,957 点，选点沿用上次来源，随后全部 9,326 点清除 | `experiments/blacklist_closed_loop_20261203_01/arms/ep83_treatment/{observer,gate}.jsonl`、`diagnostics/closed_loop_goal_geometry_01/` | 对齐 t143–147 的写入来源、选点、空间命中、动作与真实实例表面。[完整事件链](diagnostics/closed_loop_gate_results.md) |
| 同一失败案例两臂分别 470、474 步，均在 5.783020 m 处停；实际运行的闭环二臂前缀未获认证，第二例未运行 | `experiments/blacklist_closed_loop_20261203_01/{status.json,report_ep83.json,review_01/}` | 原生几何重放、逐组件散列、t13 首次差、t16 路线调用差与 t38 浮点收益差。[配对验收](aggregates/closed_loop_gate_01/paired.json) · [前沿源码](diagnostics/closed_loop_frontier_first_difference.md) |
| 两轨迹 27 和 30 次空间命中全部指向合法目标 219，命中时分别有 13 和 16 次可合法停车 | `diagnostics/closed_loop_goal_geometry_01/ep83_{control,treatment}_{final,all_surfaces}.json` | 源相机射线、实例纹理、两个像素阳性校准、两个截短阴性对照；分实例视点测地距离逐步核对。[几何与指纹](aggregates/closed_loop_gate_01/geometry.json) |
| 预列 12 集中余下 10 集的错误候选身份全部待核，优先补证 :81/:52 | `diagnostics/negative_control_screen_01.json` | 回查原始日志、语义帧、运行配置与匹配规则。[筛查报告](diagnostics/blacklist_negative_control_screen.md) |
| 单次准入在失败哨兵恢复了下一帧目标检测，成功哨兵两臂均保留检测 | `diagnostics/blacklist_next_view_01/view{83,56}.json`、`diagnostics/blacklist_next_detection_01/detection.json` | 首状态像素、RGB、姿态相同，每臂执行一个动作后重新渲染并核对两条原臂的真实检测记录；处理侧复用原 YOLO 权重及本机 DINO 回退。[视野、检测及观测重复](causal_diagnosis.md) |
| 历史触发89集；撤销即停产生14次恢复和24次退化，真值限定停车产生14次恢复和0次退化 | `diagnostics/invalidation_stop_01/{summary,triggers}.json`、`diagnostics/invalidation_rho_01/audit.json` | 全体日志筛查、计数与撤销及动作的物理行号、同一动作前缀逐步距离和原终点成败/SPL；按 t−1 查原候选距离。[阶段 D 结果](causal_diagnosis.md) |
| 两条 L 的新来源实际进入空间门后，原版下一动作改变 | `diagnostics/blacklist_gate_03/paired.json`、`diagnostics/blacklist_pointnav_01/pn83.json`、`pn56.json` | 逐帧校验 RGB、位姿、冻结源码和权重，两条原 4 步动作段全部重现，再将一次放行的目标传给原控制器。[动作实测](causal_diagnosis.md) |
| 早期两次前沿切换均重置局部控制器，保留规则和计数可排除一部分分支 | `diagnostics/blacklist_gate_02/frontier_prefix.json`、六份 A/A/L stdout、调试图 | 从初始化到首次动作分歧验证计数上界、禁用／改写打印、原前沿圈和目标位移。[前沿决策复核](diagnostics/aa_frontier_followup.md) |
| 两例近程计数撤销的选中三维点均来自合法实例 219 | `experiments/aa_wave1_20261203_01/point83.json`、`point56.json` | 对实际源帧 RGB、原始深度与掩码侵蚀区域双向投影，各唯一确定一个像素，再读同姿态语义标注。[逐点核验](diagnostics/aa_wave1_results.md) |
| 同一 seed 的未修改原版存在动作及结局变异，L 两例均匹配一条未插桩原版 | `experiments/aa_wave1_20261203_01/comparison_final.json`、各臂 `validated.json`、`diagnostics/aa_ep83_first_divergence_01/` | 对齐 H/A0/A1/L 全程动作、模式、地图打印与终点。原图首次选点差见 :83 第 31 步、:56 第 13 步。[六臂结果](diagnostics/aa_wave1_results.md) |
| 两次明确撤销的候选以及部分随后遭黑名单拒绝的新候选均有合法实例掩码证据 | `experiments/aa_wave1_20261203_01/sources83/`、`sources56/` 和同批次 `semantic83.json`、`semantic56.json` | 将所选点的来源 ID 联到写入步、原始决策 RGB 散列及仿真语义像素。八个认证帧的目标像素均匹配 toilet 219。[掩码及撤销结果](diagnostics/aa_wave1_results.md) |
| 环境目标编号与语义像素诊断的适用范围 | `diagnostics/stage_c_goal_identity_01/keys.jsonl`、同目录 `summary.json` | 核对 97 个组合的 dataset goal key、场景表散列、实例细类与既有 runtime 覆盖。五个组出现冲突。[实例身份审查](diagnostics/stage_c_goal_identity_review.md) |
| 全部 710 个失败的终步分支、L3 上游证据与未知机制 | `diagnostics/stage_c_terminal_01/terminal_evidence.csv`、`diagnostics/stage_c_attribution_01/failure_module_evidence.jsonl`、同目录的 `strata.json` | 用 UID、终步与 stdout 行核对。分支、类别和版本均保留分母。[阶段 C 总报告](diagnostics/stage_c_module_results.md) |
| 类云非空、随后明确失效、最终转探索 | `diagnostics/module_events_02/timeline.jsonl.gz`、`diagnostics/stage_c_cloud_handoff_01/positive_cycles.jsonl.gz` | 按同周期物理行序核对 12 次命中，用 :83 与 :56 比较相同计数和不同结局。[证据表](diagnostics/stage_c_cloud_handoff.md) |
| 语义机会、终步目标和前沿决策的可观察界限 | `diagnostics/stage_c_semantic_join_01/frames.csv`、`diagnostics/stage_c_terminal_geometry_02/terminal_geometry.json`、`diagnostics/stage_c_frontier_visual_02/panels.json` | 分别复核原图 SHA、逐帧实例、动作摘要与位姿、所有合法视点高度、世界前沿坐标和调试图标题。[38 集](diagnostics/stage_c_semantic_review.md) · [15 集](diagnostics/stage_c_geometry_review.md) · [六帧](diagnostics/stage_c_frontier_review.md) |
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
| 72 个匿名采样帧的外观和叠加判断 | `checkout/beliefmapnav_failure_research/diagnostics/decision_readings_01/{reader_A.csv,reader_B.csv,lock.json}`、`diagnostics/decision_link_01/{agreement.json,frame_evidence.csv}` | 校验两份判读表 SHA-256，复算两项的混淆矩阵。逐行核对原图、原日志 LF 行、决策步和已执行动作 |
| 同场景同信号的成功 ep20 与失败 ep83 在何处分开 | `diagnostics/decision_link_01/window_evidence.jsonl`，主索引两集的 `stdout_path`，该日志分别见行 201963、202371 和 404638、405415 | 对照两个锚点后的 `get_close_to_stair`、相机俯仰、`navigate`、无前沿停止及终态。完整区间及锚点起始高度差见[决策窗口结果](diagnostics/decision_findings.md) |
| 15 个末步圈内失败可由原日志证明的连续停车机会 | `diagnostics/stop_tail_02/{tail.csv,summary.json}`、`scripts/audit_stop_tail.py`（`f65dedf`）、主索引中的原 stdout | 严格回溯只跨越相机俯仰。逐集核对 `first_proven_policy_step` 与 `candidate_first_policy_step`。旧 `diagnostics/stop_tail_01` 中含身体转向的“下界”按候选长度解读 |
| 12 集的归档网格与原生几何重放 | `diagnostics/action_geometry_01/{geometry.jsonl,summary.json}`、单集 `diagnostics/native_motion_smoke_01/`、全样本 `diagnostics/native_motion_01/{geometry.jsonl,summary.json}` | 比对原动作 SHA、起点姿态、合法目标视点、末动作前后测地距离误差和楼梯高度布尔量。原生探针另记录实际场景配置和导航网格参数；逐帧对齐及中间证据等级见[核验记录](diagnostics/replay_validation.md) |
| 额外 14 个场景中 28 集的技术复核 | `diagnostics/independent_motion_sample_01/{design.json,pilot.csv}`、`diagnostics/independent_motion_01/{geometry.jsonl,summary.json}` | 原试点五个场景整体排除，保留无匹配场景、距离差、名单哈希。逐集核对末步误差和高度判据。 |
| 全部 28 个同周期阳性的首次位置 | `diagnostics/all_stair_exposures_01/pilot.csv`、`diagnostics/stair_geometry_01/{geometry.jsonl,by_outcome.json}` | 复核阳性打印到紧接的动作。21 个失败、7 个成功中各有 1 个在首次共现时位于 0.1 m 半径。 |
| 15 个失败的连续圈内末段 | `diagnostics/native_stop_tail_02/{tail.jsonl,summary.json}` | 核验原评估返回的最后距离及距离增量，复算逐步距离缓存、尾段起点及前一个圈外决策。 |
| 同时查历史动作、原图、重放 RGB 匹配及合法实例像素 | `diagnostics/semantic_review_join_01/{frames.csv,summary.json}`、各渲染批次的 `windows.jsonl` | 联结 54 帧次，52 个独立步中有 41 个可用。ep16 的两个重复步在两个批次中合法实例计数相等。 |
| 全部 2000 集的距离机会、离开、返回和成功停车序次 | `diagnostics/full_opportunities_01/{episodes.jsonl,independent_checks.json}`、`diagnostics/full_opportunity_summary_01/episodes.csv` | 复核每集的 N+1 距离、420559 个原动作以及末步指标。从区间独立计算 127 个曾进圈失败及 1290 个成功的停车分布。[统计报告与图](diagnostics/full_opportunity_results.md) |
| 首次进圈时模式的成败对照和匹配支持范围 | `diagnostics/full_opportunity_summary_01/{context.json,matched_entry_modes.json,matched_entry_pairs.csv}` | 118 对中首次为 navigate 的失败侧 22 集、成功侧 59 个配对位置。记录 9 个未匹配失败、72 个不同对照及重复选择数，另给初距差 ≤1 m 的 89 对。 |
| 旧辅助距离与运行时定义的差异 | `diagnostics/full_opportunity_calibration_02/refresh_source_check.json`、`scripts/audit_distance_refresh.py` | 同坐标比较多目标寻路请求的重建与复用，并对 DYehNKdT76V:87 的 303 个状态执行历史安装方法。 |
