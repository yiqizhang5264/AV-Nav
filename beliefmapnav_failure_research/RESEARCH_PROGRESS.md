# BeliefMapNav 失败研究交接记录

## 2026-12-07　两类具名失败、反事实与第四章选题

已完成本地两个文件夹全部 92 个 UID 的命名、哈希、服务器日志及关键帧审查。覆盖 39,542 个原决策，另取分层成功对照。41/92 在原轨迹已有合法停车机会，12 个对象近距误停中 9 个可在 7 个额外运动动作内恢复。首次明确撤销的 89 个全量触发中，有界、可放弃的真值接近分支能恢复 19 个原失败；是否能用线上信息识别仍是研究问题。本地检测服务的词尾适配错误另已通过同图同权重实验确认。

逐集判断、未决问题、可执行重建入口、临近文献、实验路径均在[完整研究报告](named_review_20261207/研究分析报告.md)。原始补录保存在服务器 `experiments/named_review_20261207/`。本次不覆盖既有评估，不在 92 个已知失败上标定方法参数。下一项科研门槛是在修正并冻结的同一感知栈下，复验路径级负证据相对候选级负证据是否具有独立效应。以下记录保留此前各阶段形成结论时的证据状态。

**截至 2026-12-03（上海），阶段 A 已完成，阶段 B 已完成成功／失败配对审查、跨场景动作重放核验及目标实例的逐帧核对。** HM3Dv1 的 2000 个身份及 710 段失败视频已核验。部署基线 SR 为 64.50%，平均 SPL 为 0.311114。已核对两个实际源码目录及 12 套有效运行配置。第一轮覆盖 9 个失败及 9 个成功，第二轮覆盖 6 个失败及 6 个匹配成功，其中一对重复。全体 2000 集均已扫描可从历史日志读取的楼梯同周期信号和末次停车机会。

服务器研究目录为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/`。Windows 对应项目为 `D:\zyq\AV_nav\beliefmapnav_failure_research`，共享研究分支为 `research/bmn-phase-ab-20261201`。SSH 使用本机已配置的 `yingu`，对应指定 IP 的 50001 端口。原始评估、源码和图像均从原路径只读访问；服务器 `checkout` 是专用研究工作树。

## 从哪里继续

**阶段 D，本轮已在真实 GPU 上验证同一原版决策的恢复。** 在 `bxsVRursffK:83` 第 143 步，从同一现场状态恢复两次，两次各 222/222 个决策前分组与未打断原版一致，前沿输入输出、PointNav 目标和右转动作也相同。决策后两副本各有 1 个绘图收益分组不同。另在两个独立 CPU 进程复算五次局部控制器调用，动作全部匹配原 GPU，第 143 步单独清零隐状态变为前进，单独清零上一动作变为左转。GPU 运行树见 `experiments/same_decision_restore_20261203_01/`，提交 `ebece3a`。独立 CPU 验证分别完成了四元数身体恢复、软件传感器恢复、语义地图侧文件与下一次原生写入。完整 GPU 状态的连续闭环恢复尚未认证。[方法、数据与实际边界](diagnostics/decision_restore_results.md)

**已按授权追加两段仅观察的原版前缀。** `experiments/matched_handoff_prefix_20261203_01/` 固定于 `c7bb94b`，物理 GPU 1，用时 14 分 50 秒，696.57 MiB。历史失败 `:81` 记录 105 步，历史成功 `:52` 记录 125 步，均保持原门控，放行 0 次。两集各有一个首次合格命中，分别在第 79、99 步。总计 2 次插入、6 次空间命中、4 个合格决策，两次插入和六次命中选中的点全部经来源射线确认为合法实例 219。命中时 5 次可合法 STOP，另 1 次（:52 t98）仍需接近。:52 的首次合格支持跨越 0.25 米实际平移，两次选点相距 3.89 厘米。两段共 230 步的动作和模式均与原轨迹相同。这些前缀在截断处结束，没有新的整集 SR 或 SPL。[逐点报告及历史图像配准](diagnostics/matched_handoff_appearance.md) · [预算、样本与机会数](aggregates/matched_handoff_passive_points_01/summary.json)

**续做优先级。** 在其他场景、其他类别补证相同门控机会中的错误候选；并用同后端 GPU 原版检验同一检查点恢复后连续数步的感知、地图与导航。原强信号小组扣除已研究四例，余下八例中，非 toilet 且至少有两次后续代理步的为 `XB4GS9ShBRE:44`（sofa）和 `svBbv1Pavdk:31`（plant）。两者仍需定向确认真实门控机会与选点归属。这一对不同类别，不能估计类别效应。

**历史记录，首对完整闭环已执行，已按预登记条件停止扩跑。** `bxsVRursffK:83` 新对照 470 步失败，单次放行 474 步失败，均走 52.737409 m，终点距最近合法视点 5.783020 m，SPL 均为 0。原成功例 `:56` 的两臂未运行。固定执行提交 `67f051ef6506eb5f826f91a93aad2d4f51f59a0c`。原始记录、启动计划及退出状态在服务器 `experiments/blacklist_closed_loop_20261203_01/`。GPU 3 的本批服务已退出，整个批次 52 分 41 秒。独立核验、原生几何重放、原始日志和复核命令已归档。[完整报告与命令](diagnostics/closed_loop_gate_results.md) · [逐臂指标](aggregates/closed_loop_gate_01/paired.json)

第 143 步，单次放行使检测到的合法马桶 219 进入目标导航。第 144 步，新观测写入 4,957 点，选点滞回沿用上一点，空间黑名单将全部 9,326 点清除。第 147 步再次具备两份新来源，但本集的一次放行已用尽。排除处理臂第 143–146 步的四个原地转向，两臂的动作和模式逐项相同；在对照的 27 次、处理的 30 次空间命中中，全部选点都经语义网格确认为 219。对照中有 13 次位置可合法 STOP，另有 14 次仍需接近。两臂分支前动作及观测相同，内部状态在第 13 步开始不同，整集干预配对认证失败，无法估计净恢复率。[门控、几何和归因边界](diagnostics/closed_loop_gate_results.md) · [前沿数值差定位](diagnostics/closed_loop_frontier_first_difference.md)

**前次的取样依据。** 12 例历史强信号中，扣除原哨兵后 10 例缺少选点身份。原 `:81` 失败与 `:52` 成功同场景、同类、同配置，初距差 0.06580 m，于本轮优先补录。此前对 2000 集的撤销即停实验与此次重新准入干预分别记账，前者无条件停车 14 集恢复、24 集退化，带协议真值的 Oracle 为 14 集恢复、0 集退化。[负对照筛查](diagnostics/blacklist_negative_control_screen.md) · [既有停车反事实](causal_diagnosis.md)

**首批小规模配对复现已完成。** 两集各三臂，共 1922 个动作。:83 两次未改动原版分别为 470 步失败与 159 步成功，第 31 步选中的前沿已不同。:56 的三条复现均成功，用步为 211、306、306。两条记录版各自完整匹配一次无记录原版。两集第 140／142 步撤销的目标点各有一个可追溯来源，其掩码覆盖的合法实例均为 toilet 219，比例为 97.77% 和 98.10%。一例此后再未进入目标导航，一例第 303 步重新进入并成功。下一轮优先在相同决策前缀上验证撤销后的替代决策，单独记录前沿排序过程。[六臂结果和证据入口](diagnostics/aa_wave1_results.md)

本批的服务器独立目录为 `experiments/aa_wave1_20261203_01/`。实际迭代器核对两集全局索引 796、769，两个起点、3 个目标实例及 269 个目标视点均与原始数据一致。第一次启动因 Qwen 与 worker 共享显存，SAM2 在首个动作前申请 512 MiB 失败。失败记录保存在 `arms/ep83_A0/`。正式批次将专用 Qwen 的显存预留由 65% 调到 50%，复用同一权重、dtype、单请求上限及导航源码，六条统一采用该设置。执行次序、截止时间见 `plan.json`，当前状态见 `paired_02/status.json`，专用执行工具固定于 `6f12537`。前期身份核对、历史资源审查和监控日志均可独立复核。

本批运行前冻结了两批诊断样本。首批为同场景同目标、同样在计数 21 撤销候选的失败 `bxsVRursffK:83` 与成功 `:56`。首批共 6 条，实验前按历史长度估计 2.04–2.31 worker 小时，实际累计 1.78 worker 小时。次批保留跨层目标及楼层退出的两对对照。[样本、判据和资源清单](diagnostics/aa_pilot_protocol.md)

**阶段 C 的全量终止分支审查。** 2026-12-03 已将 420559 个原始决策及全部 710 个失败的终止分支定位到评估值、策略打印、源码路径和决策步。319 集因接近内部平面目标而 STOP，117 集在前沿为空分支 STOP，4 集由底层目标导航返回 STOP，270 集用完预算。新完成的 38 集实例语义联结、15 集目标点几何和六张前沿图提供了候选准入、跨层歧义、导航目标失效和路线选择的正反例。服务器逐集文件为 `diagnostics/stage_c_attribution_01/failure_module_evidence.jsonl`，每行保留终止模块、上游观察和待补证据。下一实验先核对候选身份的连续性以及前沿过滤前后的可选集合，再做小样本配对干预。[跨模块结果与续做入口](diagnostics/stage_c_module_results.md)

**全量 CPU 审查已获授权并完成。** 2000/2000 集、420559 个决策前状态通过核验，重放的末步前后距离、SPL、SoftSPL 最大绝对误差均为零。710 个失败中 127 集曾进圈，112 集在末次决策前已离开，15 集在末次决策前仍在圈内；另外 583 集全程没有符合协议距离的决策。1290 个成功中 9 个于首次机会即停，累计第 4 次机会停车为中位数。首次进圈模式的 118 个同场景、同目标、同运行批次配对中，失败侧 22 个、成功对照侧 59 个处于目标导航。详情、匹配限制、证据与研究图见[全量停车机会结果](diagnostics/full_opportunity_results.md)。逐步距离在服务器 `diagnostics/full_opportunities_01/episodes.jsonl`。

在全部 710 个失败中，15 集在最后一次决策前满足 STOP 的距离条件，其中 14 集在动作后仍满足。两个都出现目标地图与楼梯信号的案例，其楼梯接近动作各有 72 次，后续分别走向无前沿停止与目标导航成功。独立读图记录、原动作和局部反证见[决策窗口结果](diagnostics/decision_findings.md)，重建轨迹能支持哪些历史判断见[重放对齐核验](diagnostics/replay_validation.md)。

原生重放在校准 12 集和另外 14 个场景的 28 集均复现历史末次动作前后距离，楼梯判据亦一致。上述 15 个失败在重放中连续处于停车半径的末段为 2–55 次决策。6 集的 54 帧次中，43 帧次可配准并核对合法实例像素，去重后为 41/52。ep16 第 99–104 步持续可见 toilet 446；在第 101、102、104 步，原始日志记录目标地图非空、行动为接近楼梯。逐步结果、源路径与复现命令见[重放核验](diagnostics/replay_validation.md)；逐帧明细在服务器 `diagnostics/semantic_review_join_01/frames.csv`。

| 需要回答的问题 | 入口 |
|---|---|
| 某一集是什么场景、目标、策略版本，在哪里看原图和动作？ | `data/episode_master_index.csv`。唯一键为场景名加冒号加场景内 Habitat ID。另有成功、失败子索引。 |
| 2000 条如何构成，是否混入重启尾段？ | [完整性报告](data_integrity_report.md)，机器审计在 `validation_02/audit.json` |
| 论文原理、代码真实控制顺序、发布与部署的差异？ | [系统机制审查](system_analysis.md)、[版本审计](baseline_version_audit.md) |
| 哪些现象已统计、哪些还依赖未采集数据？ | [终态和行为统计](failure_statistics.md)、[试点案例](diagnostics/offline_visual_review.md)、[归因规则](failure_taxonomy.md)、[可用性矩阵](diagnostic_experiment_plan.md) |
| 对应哪一行日志、配置或源码？ | [证据索引](EVIDENCE_INDEX.md)，试点事件为 `data/event_records.jsonl`，该文件只覆盖 18 个试点样本 |
| 下一轮样本和对照如何取？ | [研究方案](research_plan.md)、[决策记录](DECISION_LOG.md) |
| 六对窗口及原生动作重放如何核对？ | [抽样与匿名次序](decision_review.md)、[逐帧与日志联结](diagnostics/decision_findings.md)、[几何和图像对齐](diagnostics/replay_validation.md) |

## 真实执行记录

- 2026-12-01。在两个指定来源扫描 13 个 attempt，独立解析结果、stdout、数据集、运行序号及视频清单。12 个有完整结果，1 个重启零结果。2000 个起始朝向全部通过核验。没有重复、遗漏、未决身份或缺少失败视频。9 早期、101 v1、1890 v2。分版本结果在完整性报告中。
- 2026-12-01 至 02。审查本地 PDF 和固定提交，重建适配器并核对两个服务器源码快照、七项资源权重和历史启动目录。三个解析器时期必须保留；v1 的部分历史服务信息为 unknown。12 个有效分片的 Hydra 参数可分别回溯。
- 2026-12-02。新增非零 JPG 与未完成尾段检查，另建 `validation_02`，未覆盖 `validation_01`。420559 个编号 JPG 无零字节，710 个视频头与目录帧数一致。9 对首中末内容抽查通过。
- 2026-12-02。9 对试点完成日志事件提取。ep16 三个周期报告已有目标并继续靠近楼梯，末步策略距离 0.4253 m、环境距离 3.9045 m。全量对应打印信号出现在 21/710 个失败和 7/1290 个成功中。另有 14 个失败在最后步进后已处于成功距离内但末动作非 STOP。两种观测允许共存；可恢复性尚未检验。
- 2026-12-02。本地运行原仓库 82 项测试，其中 1 项因环境跳过，其余通过。独立研究 10 项测试在本地与服务器分别通过。本阶段只用 CPU、磁盘和已有视频，无新 Habitat/GPU 推理、训练或付费调用。
- 2026-12-02 至 03。用固定种子取 6 对样本，匹配同场景、类别和 attempt，初始距离差最大 0.762 m。每集抽 6 帧，两个同家族模型独立读图后锁定并联结结果。72 帧在外观和叠加两项上分别完全一致。清楚可辨外观 21 帧，不确定 10 帧，未见 41 帧；有叠加 7 帧。尚需独立实例真值来判断外观和合法任务目标是否对应。
- 2026-12-03。复核末次动作前距离共找到 15 个未停车的失败，全部在步 499。用 `audit_stop_tail.py`（修订版 `f65dedf`）对照 Habitat 动作实现。仅凭连续相机俯仰可回推的严格下界在全部 15 集均为 1。允许向前跨越身体转向则有 7 集候选窗口至少 2 步、4 集至少 3 步，最长 10 步。原 `stop_tail_01` 的“下界”字段按候选窗口使用，新结果保存在 `stop_tail_02`。
- 2026-12-03。12 集均在 CPU 上从数据集起点重放原动作。归档导航网格配合手算转向仅 1 集通过终点及换层核验。按历史场景、智能体尺寸、导航网格设置和 Habitat-Sim 0.2.5 的原生动作重建后，12 集均通过。末动作前后两项测地距离与原指标的差均为 0。中途哪些帧能对应原观测，仍须逐帧检验。

## 复现命令

在研究根目录运行。以下为已执行的版本与输出名。重复运行时选用新的输出目录／文件名，各工具拒绝覆盖已有结果。生成正式索引的代码提交为 `a1ef847`；配置与同序媒体复核为 `f26dca1`，分层比较为 `72f4de1`。后续分支提交归档小型结果与文档。

```bash
P=/home/zyq/miniconda3/envs/vlfm/bin/python
Z=checkout/beliefmapnav_failure_research
B=/home/zyq/BeliefMapNav-repro/c9800d0
V=/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b
I=validation_02/episode_master_index.csv
$P scripts/build_episode_index.py --probe-video-headers --out validation_02
$P scripts/source_audit.py deployed --root "$B" --root "$V" --reference "$Z/upstream_reference.json" --weights --output evidence/source_audit_v2.json
$P scripts/runtime_summary.py "$I" evidence/runtime_02
$P scripts/capture_deployment.py "$I" evidence/deployment.json
$P scripts/paired_pilot.py "$I" "$Z/diagnostics/manifest_pilot_dec01/video_pilot.csv" diagnostics/paired_03
$P scripts/media_alignment_pilot.py "$I" diagnostics/paired_03/matches.jsonl diagnostics/media_alignment_02
$P scripts/screen_endpoints.py "$I" diagnostics/screen_02
$P scripts/scene_contrast.py "$I" diagnostics/screen_02/endpoint_observations.csv diagnostics/screen_02/scene_contrast.json
$P -m unittest discover -s "$Z/tests" -v
```

第二轮的索引、窗口抽样和匿名化命令见[决策审查记录](decision_review.md)。下面列出读图联结、严格尾窗审计及两种 CPU 重放在服务器研究根目录下的调用方式，重建时使用新的输出路径。

```bash
I=data/episode_master_index.csv
S=diagnostics/decision_pilot_01/pilot.csv
R=checkout/beliefmapnav_failure_research/diagnostics/decision_readings_01
$P scripts/link_review_evidence.py "$I" "$S" diagnostics/decision_review_01/private/key.csv "$R/reader_A.csv" "$R/reader_B.csv" diagnostics/decision_link_01
$P scripts/audit_stop_tail.py "$I" diagnostics/last_opportunity_01/windows.csv diagnostics/stop_tail_02
H=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$H" $P scripts/probe_action_geometry.py "$I" "$S" diagnostics/action_geometry_01
env CUDA_VISIBLE_DEVICES= PYTHONPATH="$H" $P scripts/probe_habitat_motion.py "$I" "$S" diagnostics/native_motion_01
```

在本地仓库工作区重建发布指纹时，用 `scripts/source_audit.py reference`，指定 `--repo tmp/BeliefMapNav-official --adapters adapters/beliefmapnav --archive tmp/beliefmapnav-source-c9800d0.tgz --output <新文件>`。这里的脚本位于 `beliefmapnav_failure_research/scripts`。渲染或重新抽取小样本时，`video_pilot.py` 接受 manifest、新输出目录、私有 scratch、种子 20261201 和 `--sentinel bxsVRursffK:16`。大型索引、逐步日志摘录和图像留在服务器或私有工作区；`aggregates/` 包含跨机核对的小型汇总。

## 下一轮与资源

28 集同周期信号的首次共现距离已全部核验。21 个失败中仅 ep83、7 个成功中仅 ep20 在该步处于停车半径。后续重点是另外 26 集中较远的候选是否属于合法实例、路径是否必须换层，以及何时退出楼梯流程。对 15 个末步圈内未停车样本，已恢复 2–55 步的连续尾段，待查的是当时有哪些可用于停止的在线证据。扩展归因时另抽未打印该信号的失败和成功，记录打印覆盖率、真实误报与漏报。按[重放核验](diagnostics/replay_validation.md)筛选可用帧；闭环采集所需字段为候选的保留／失效理由、点云高度和前沿过滤前后集合。

全量原动作已按成败、场景、目标类别、运行版本统计首次进入合法停车半径、机会持续时间与是否返回。后续优先复核 39 个仅成功侧首次进入目标导航的配对，同时保留 2 个反向对和 20 个两侧均进入目标导航的配对作为反证来源。先从原始窗和短时语义渲染区分合法目标是否可见、线上是否留下检测／写入证据；若关键区别仍依赖未记录的候选身份或前沿状态，另行申请配对策略复跑。对 583 个从未进圈的失败按最小距离和原标签另行抽样。此次匹配是全量统计后的描述性比较。

此前按 28 集先导估算并获得全量重放资源授权，预算为单个 CPU 工作进程、2 GiB 内存、1–2 小时、1 GiB 磁盘。固定提交 64b0d3a，在历史 Habitat-Sim 0.2.5 中原生执行同一动作序列，复用同场景配置。正式全量进程实测 533.7 秒、峰值 RSS 594576 KiB、数值输出与运行日志约 14.8 MiB，GPU 0、付费 API 费用 0。25 集校准及一集原方法核对另记在 `diagnostics/full_opportunity_calibration_0{1,2,3}/`。旧辅助探针单个中间距离差 0.08004 m，逐状态历史源码参照和正式版本数值一致。

本地原仓库 82 项测试中 81 项通过、1 项环境跳过。独立研究的 47 项测试在本地和服务器均通过。楼梯同周期汇总与语义逐帧明细分别位于 `diagnostics/stair_geometry_01/by_outcome.json` 和 `diagnostics/semantic_review_join_01/frames.csv`。本次全量逐集表、匹配表和汇总数据在 `diagnostics/full_opportunity_summary_01/`。

如需完整策略 A/A，**一个待审批的资源示例**为 6 个失败与其 6 个匹配成功、每集重复两次，共 24 条轨迹。八个有计时的完整分片平均每集 9.12–16.04 分钟，每次动作 3.16–3.57 秒；按分片均值范围估算约 3.65–6.42 worker 小时，若 24 条均耗尽 500 步约 11.9 worker 小时。工作进程和共用视觉／语言服务还需分别核对显存与可用性。结构化日志若上限 4 KiB/决策，12000 步的日志上限约 47 MiB，另计实际选取的快照。服务器 12 月 2 日 09:32 的 4 块 RTX 6000 Ada 当时均已有显存占用；资源预估未转为排队或启动任务。使用现有本地服务无需付费 API。具体样本、匹配、窗口、资源与批准情况须在实际复跑前登记。

阶段 C 的全量终步证据与逐集未知项均已归档。阶段 D 的首次停车 Oracle 和局部准入实验见页首。全量 L2–L5 裁决、准入后的完整闭环配对、创新查重与最终在线算法的成败及 SPL 仍待完成。
