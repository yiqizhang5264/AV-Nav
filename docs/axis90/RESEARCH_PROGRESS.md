# 第四章复看实验进展

## 2026-12-20 16:27　92 集切换到反证纠错版并全部从出生点重评

按用户要求在 16:25 停止旧目录 `/home/zyq/AV-Nav/runs/ch4_live92_20261220b` 的调度器、两条轨迹和两组专属服务。旧进度文件留在最后运行状态。9 集完成（2 成功），qyAac8rV8Zk:39 和 TEEsavR23oF:79 两条部分轨迹不参与统计，81 集未启动。停止清单存于新目录的 previous_stop.json。

新目录 `/home/zyq/AV-Nav/runs/ch4_reconcile92_20261220a`，独立调度器 a99fbf5、独立策略 fb577fc，使用 `ch4_reconcile:latest`，即先用跨视角反证和正证确认改选，再用最近的可靠表面引导接近。名单和逐集配置与旧批次逐条相同，92 集全部重新运行。Qwen3.5-9B 保持 CPU BF16 现场推理，未使用单集调试时的请求缓存。GPU 2 当时已有高负载，改用同型号的 0 和 3。启动命令如下，已有目录不得再次提交。

```bash
cd /home/zyq/AV-Nav/runs/worktrees/axis90-live92-a99fbf5
/home/zyq/miniconda3/envs/vlfm/bin/python -Bu scripts/ch4_live92.py /home/zyq/AV-Nav/runs/ch4_reconcile92_20261220a --gpus 0 3 --reconcile-latest
```

启动时 PID 3620211，首两集为 zt1RVoi7PcG:84 和 6s7QHgap2fW:6。查看新目录 progress.json、events.jsonl 和各集 run/prefix.jsonl 判断实时进度。批次尚未完成。只对执行和来源验收通过的终局统计，区分复看触发、反证成立、实际改选和改选后成功。不得把改选后的成功直接解释为改选导致的恢复。

## 2026-12-20　DYehNKdT76V:75 反证纠错与从出生点验证

独立原型从 t84 识别相反证据，t97 交还原生控制时生效。原策略 99 动作误停；只筛选原生历史点云的完整策略 t130 撤销沙发，500 步超时；以近期可靠表面引导接近的完整策略 t135 成功，136 动作、9.087 m、SPL 0.43734。回放指标一致。视点联合复核没有完成。额外分支分离了坐标清缓存、反证剔除与表面选择，另有四项几何扰动和输入反事实。live01 在干预前中止，不纳入结果。各运行命令、哈希、原型限制和服务续启记录见[完整报告](dy75_reconcile.md)。数据在服务器 `/home/zyq/AV-Nav/runs/ch4_instance_contradiction_20261220a/`。下一步用未参与开发的多实例样本与成功对照检验误撤销率，保持原 92 集策略不变。

## 2026-12-20　DYehNKdT76V:75 单集离线审计

按已执行动作回放，两个检查集的 RGB 分别匹配 31/31 和 18/18。原生目标点与 t65 扶手椅 178 的深度像素吻合，t97 碰撞后 t98 触发近距停车。详见[时间线与复查命令](dy75.md)。未更改批量策略，未测定可恢复性。

## 2026-12-20　两目录 92 集在线评估已启动

12:34 北京时间启动独立队列，运行记录见[两目录批量评估](live92.md)。两路均已通过实际 Habitat 渲染，zt1RVoi7PcG:84 与 6s7QHgap2fW:6 已开始产生动作记录。剩余 90 集自动排队。此处仅记录起跑状态，最新结果读取服务器 ch4_live92_20261220b/progress.json 及 results.jsonl。尚未核定全批结果。

## 2026-12-20　按实际已完成站点提前复核，确认后立即转入接近

已启用 4cb2c5e，详见[实验、适用范围与复查命令](early.md)。p53SfW6mjZe:42 的 t269 冻结现场通过首站确认，剩余 B 被取消，依次恢复水平、前进、STOP。Habitat 成功，距合法视点 0.04269 m，分支无碰撞。原轨迹同样成功。未重跑全策略，不计作救回。下一次开发集评估单列自然提前确认、原生终局与主动停靠来源，并记录额外推理耗时。

## 2026-12-20　预先规划的单站可独立做一次语义复核

已接入 ch4_evidence:install，保留每站两次替代与原生确认。详见[单站复核、命令和实验记录](single.md)。单图初版 4f57fb1，探针修正 edcfdfd，当前控制器 5beb8a5，事后核查 b903ec4。p53SfW6mjZe:42 的旧图 t234 语义肯定，但共享点云 792/1,394 属于床。增加边缘匹配否决后，该图在送图前拒绝。t269 和 t271 分别独立送一张图后获肯定，均来自同一位置。未执行新停靠。历史 132 条站序记录中无单站，强制接口检查不计入自然终局。下一步按真实初始站数统计触发和 STOP 来源。

## 2026-12-20　当前在线版本每站至多两次替代

4abcc7c 在 ch4_evidence:install 中启用每轮每站最多两次替代，原站计为第 1 次尝试，两个替代依次计为第 2、3 次。失败事件 replacements_left 为本次失败后可供选择的位置数上限。换站或新轮重置，重新取景不扩充三轮和 96 步上限。无候选、站间距不合格或无剩余预算仍可能提前退出。历史入口保留原上限。没有接入边界原型。单站无法跨位置关联，原生单图确认仍按自身条件执行。

服务器 T=/home/zyq/AV-Nav/runs/ch4_station_retry_20261220a，G=/home/zyq/AV-Nav/runs/ch4_evidence_guard_20261220a，R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research，P=/home/zyq/miniconda3/envs/vlfm/bin/python。工作树在 /home/zyq/AV-Nav/runs/worktrees/ 下。T/vision/plan.json 为临时视觉服务记录，MobileSAM 初始化期间有 HTTP 超时重试，最终成功，已释放。

- 在 axis90-0f95f87 用 GPU 2 运行 `"$P" -Bu scripts/ch4_guard_rebuild.py "$R" "$G/live01" "$T/rebuild" --all --service "$T/vision"`。Habitat 复现原 243 步的四类传感器逐步散列，记录的掩膜指标差异为 0，未重跑策略。参见 T/rebuild/rebuild.json。
- 在 axis90-4abcc7c 用 CPU 运行 `"$P" -Bu scripts/ch4_station_retry_probe.py "$G/live01" "$T/rebuild" "$T/probe01"`。重建已记录的 7 次更新和 10,757 个跟踪点，复现了 t222 第一次替代的计划键与路径，以及 t237 被拒照片的完整文件散列和取景检查。t237 调平，t238 新 B 点 (−2.15,−8.10) m，路线终点 (−2.339915,−8.005848) m，剩余接管 48 步。此时仍待 B、C。检查截于首次新 PointNav 动作请求。未产生新照片、联合复核或新导航终局。
- 用本地 ch4_c_framing_20261219a/instance.json 的 1,165 顶点、[原网格投影](../../scripts/ch4_guard_audit_mesh.py)与 local.aim 事后核查上述两处。yaw 60°、pitch −30° 时水平边界分别为 [77.56,506.40] 和 [138.15,550.71] px，均无越界，不代表已证实无外部遮挡。真值未用于选点。
- 首次单测夹具漏填 height，补齐后本地 `python -m unittest discover -s tests -v` 共 216 项，215 通过，1 项缺 OpenCV 跳过。服务器复测受影响的原有两项和新增 6 项通过。未启动两目录批量评估。复查时使用新输出路径。

## 2026-12-20　两个目录自然终局评估前核验

[核验工具](../../scripts/ch4_ready_inventory.py) 版本 0f95f87。本地两目录的视频文件长度、SHA-256、标签和联合键均与 12 月 18 日清单匹配。服务器从主索引独立筛选两类失败，逐一核对 92 份 spec、实际数据分片及行、类别、起始位姿、场景文件、导航网格与非空合法视点。两端八列身份及分层字段的 SHA-256 同为 cbceee1d466278bd161511a4683717e1f3789a602b2b209f3a5f072cf0cea084。没有逐帧解码、启动导航或占用 GPU。

12 个 bad_stop_true_positive 和 80 个 false_negative，合计 13 场景，6 类目标。6s7QHgap2fW:6 原始策略哈希与此次部署不同。逐集清单在本机 D:/zyq/AV_nav/runs/ch4_ready92_20261220a/local/ 和服务器 /home/zyq/AV-Nav/runs/ch4_ready92_20261220a/server/。pilot=1 共 9 行，覆盖全部非空标签与类别组合、9 个场景，仅首批排除已开发的 p53SfW6mjZe:42。这批属于历史发现样本，不用于独立测试。未运行首批。

本地从此工作树根目录运行 `python scripts/ch4_ready_inventory.py --videos D:/BeliefMapNav/hm3dv1_failure_videos_4plus3.BDHE6J --exclude-pilot p53SfW6mjZe:42 ../../runs/ch4_pair92_20261218/inventory/roster.csv ../../runs/ch4_ready92_20261220a/local`。服务器从 axis90-0f95f87 运行 `/home/zyq/miniconda3/envs/vlfm/bin/python -B scripts/ch4_ready_inventory.py --specs /home/zyq/AV-Nav/runs/ch4_canonical_2000_20261212/specs --exclude-pilot p53SfW6mjZe:42 /home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/data/episode_master_index.csv /home/zyq/AV-Nav/runs/ch4_ready92_20261220a/server`。如复核须使用新输出目录。本地 210 项单测，209 通过，1 缺 OpenCV 跳过，对应文件在服务器补测 2 项通过。

## 2026-12-20　原生确认、替代站与历史表面

[离线核验](boundary.md)定位 live01 t219 原生单图确认和 t237 替代 B 站取景失败。实到位置 60 种姿态均无法完整入画。旧三站借助两个其他位置的历史表面恢复几何关联，保留原正确像素对的 71.04%。混入整床仍有通过案例。未更改在线控制、未调用联合复核。下一步区分身份、边界、停靠点，并在相邻同类实例上检验。

## 2026-12-20　预算继承与实测取景

[修正报告](guard.md)包含固定输入对照、真实截断与错误关联反例、离线掩膜干预和重新从出生点运行的结果。修正后 live01 成功，243 动作，SPL 0.283607。t237 截断拒绝，t239 继承三轮记录，t242 原生 STOP。零次联合请求。下一步检查同类邻物和抱枕等附着物的分割一致性，不能把两次自然路线之差计为修正收益。

## 2026-12-20　从出生点自然终局

[整集报告与复现命令](birth.md)记录前三次显存中断及重新从 t0 启动的 run04。313 动作，原生导航 t312 STOP，成功，SPL 0.232448。两次复看都在联合请求前退出。独立回放 313 组传感器及 79 帧语义核验通过。下一步分开检验同一物体的轮次继承、不同物体的拒绝以及几何外包体与实拍截断不一致，不在本集调阈值。

## 2026-12-19　闭环停靠已完成

[闭环报告与复现命令](docking.md)记录 t190 之后的实测轨迹和拒绝对照。live02 与 native01 在 t257 复核，t259 STOP，任务正常结束，成功值 1，SPL 0.274925。wrong02 拒绝 A 站床边替换，没有发出接近或 STOP。核对了两条轨迹的终点 RGB 和独立语义重放。只验证了一个已恢复历史触发的开发案例。下一阶段需确认独立目标、同类干扰与自然触发条件下的误判、退化和时间成本。

## 前序取景及离线验证

2026-12-19　HM3Dv1 p53SfW6mjZe:42，固定 t190 触发。

1. [取景诊断](c_framing.md)和[取景验证](pose_fit.md)已完成。稳定更新包围盒并选取可执行的实际落点后，09 组的第三轮三站均入画，C 在 t257，零碰撞。未做自然终局。
2. [跨视角空间验证](association.md)已完成。重放 21 次历史点云更新，C 的掩膜命中率 57.66%。单独按三站双向匹配均通过。09 和 05 的四组复核均按计划执行，原职责两组不确定，语义任务两组肯定。09 无统计提示的语义任务有输出矛盾。位姿误差试验显示邻域冲突检查能降低部分误拒。
3. 可复现命令、数据散列、环境和测试见各报告末节。[决策记录](DECISION_LOG.md)与[证据索引](EVIDENCE_INDEX.md)给出结论边界。下一阶段优先查同类邻物、错误稳定分割、真实里程计漂移以及语义冲突，预先固定参数和独立开发样本。勿将该片段计作整集恢复。
