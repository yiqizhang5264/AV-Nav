# BeliefMapNav 失败研究交接记录

**截至 2026-12-02（上海），阶段 A 已完成，阶段 B 完成原始数据的离线试点。** HM3Dv1 的 2000 个身份及 710 段失败视频已核验。部署基线 SR 为 64.50%，平均 SPL 为 0.311114。两个实际源码目录和 12 套有效运行配置已核对。完成 9 个失败及 9 个成功的抽样诊断，并用同一事件提取程序扫描了全部 2000 集。

服务器研究目录为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/`。Windows 对应项目为 `D:\zyq\AV_nav\beliefmapnav_failure_research`，共享研究分支为 `research/bmn-phase-ab-20261201`。SSH 使用本机已配置的 `yingu`，对应指定 IP 的 50001 端口。原始评估、源码和图像均从原路径只读访问；服务器 `checkout` 是专用研究工作树。

## 从哪里继续

最新补查已利用距离增量验证全部 2000 集的最后一次决策。15 个失败集当时已满足 STOP 的距离条件。第一批审查对象为 6 个失败及 6 个匹配成功，原结果与逐集窗口在 [决策审查记录](decision_review.md)。新增结果更新了下文 14 个终态近目标案例的取证进度。

| 需要回答的问题 | 入口 |
|---|---|
| 某一集是什么场景、目标、策略版本，在哪里看原图和动作？ | `data/episode_master_index.csv`。唯一键为场景名加冒号加场景内 Habitat ID。另有成功、失败子索引。 |
| 2000 条如何构成，是否混入重启尾段？ | [完整性报告](data_integrity_report.md)，机器审计在 `validation_02/audit.json` |
| 论文原理、代码真实控制顺序、发布与部署的差异？ | [系统机制审查](system_analysis.md)、[版本审计](baseline_version_audit.md) |
| 哪些现象已统计、哪些还依赖未采集数据？ | [终态和行为统计](failure_statistics.md)、[试点案例](diagnostics/offline_visual_review.md)、[归因规则](failure_taxonomy.md)、[可用性矩阵](diagnostic_experiment_plan.md) |
| 对应哪一行日志、配置或源码？ | [证据索引](EVIDENCE_INDEX.md)，试点事件为 `data/event_records.jsonl`，该文件只覆盖 18 个试点样本 |
| 下一轮样本和对照如何取？ | [研究方案](research_plan.md)、[决策记录](DECISION_LOG.md) |

## 真实执行记录

- 2026-12-01。在两个指定来源扫描 13 个 attempt，独立解析结果、stdout、数据集、运行序号及视频清单。12 个有完整结果，1 个重启零结果。2000 个起始朝向全部通过核验。没有重复、遗漏、未决身份或缺少失败视频。9 早期、101 v1、1890 v2。分版本结果在完整性报告中。
- 2026-12-01 至 02。审查本地 PDF 和固定提交，重建适配器并核对两个服务器源码快照、七项资源权重和历史启动目录。三个解析器时期必须保留；v1 的部分历史服务信息为 unknown。12 个有效分片的 Hydra 参数可分别回溯。
- 2026-12-02。新增非零 JPG 与未完成尾段检查，另建 `validation_02`，未覆盖 `validation_01`。420559 个编号 JPG 无零字节，710 个视频头与目录帧数一致。9 对首中末内容抽查通过。
- 2026-12-02。9 对试点完成日志事件提取。ep16 三个周期报告已有目标并继续靠近楼梯，末步策略距离 0.4253 m、环境距离 3.9045 m。全量对应打印信号出现在 21/710 个失败和 7/1290 个成功中。另有 14 个失败在最后步进后已处于成功距离内但末动作非 STOP。两种观测允许共存；可恢复性尚未检验。
- 2026-12-02。本地运行原仓库 82 项测试，其中 1 项因环境跳过，其余通过。独立研究 10 项测试在本地与服务器分别通过。本阶段只用 CPU、磁盘和已有视频，无新 Habitat/GPU 推理、训练或付费调用。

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

在本地仓库工作区重建发布指纹时，用 `scripts/source_audit.py reference`，指定 `--repo tmp/BeliefMapNav-official --adapters adapters/beliefmapnav --archive tmp/beliefmapnav-source-c9800d0.tgz --output <新文件>`。这里的脚本位于 `beliefmapnav_failure_research/scripts`。渲染或重新抽取小样本时，`video_pilot.py` 接受 manifest、新输出目录、私有 scratch、种子 20261201 和 `--sentinel bxsVRursffK:16`。大型索引、逐步日志摘录和图像留在服务器或私有工作区；`aggregates/` 包含跨机核对的小型汇总。

## 下一轮与资源

首先按研究方案盲核独立样本，标出已知阳性、无记录及边界步。复查 28 个同周期信号中候选是否为合法实例、楼梯是否必经；对 14 个近目标未停样本分别判定最早何时进入成功半径以及之后还有没有决策机会。这两类问题都可以先回读原始记录。连续语义像素、候选三维身份、可达替代路径和完整 frontier 备选收益缺失时，优先申请窄窗口动作回放。

如需完整策略 A/A，**一个待审批的资源示例**为 6 个失败与其 6 个匹配成功、每集重复两次，共 24 条轨迹。八个有计时的完整分片平均每集 9.12–16.04 分钟，每次动作 3.16–3.57 秒；按分片均值范围估算约 3.65–6.42 worker 小时，若 24 条均耗尽 500 步约 11.9 worker 小时。工作进程和共用视觉／语言服务还需分别核对显存与可用性。结构化日志若上限 4 KiB/决策，12000 步的日志上限约 47 MiB，另计实际选取的快照。服务器 12 月 2 日 09:32 的 4 块 RTX 6000 Ada 当时均已有显存占用；资源预估未转为排队或启动任务。使用现有本地服务无需付费 API。具体样本、匹配、窗口、资源与批准情况须在实际复跑前登记。

尚未开展逐集 L2–L5 全量裁决、A/A 行为重现、闭环反事实／Oracle、创新查重或最终算法评测。已确认的是原始身份、运行版本、可直接读取的行为及对照差异。能恢复几集、原成功会退化几集以及净 SR/SPL 增益均待配对实验。
