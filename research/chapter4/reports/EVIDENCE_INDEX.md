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

| 原版弱线索的连续身份 | ch4_natural_bed_full_history_01/trace.json | 从 t0、t12 的弱框，经 t51 首次原版确认，到 t82 STOP 的真值、掩码与请求绑定。 |
| 真实复核端点与校准 | ch4_live_20261211_a/{fit288_complete_verifier,fresh60_complete_verifier,fit288_review_oof,fresh60_review_evaluation}.json | 全分支真实确认器与单次动作价值，保留空回复和未到达。代码 f02ff13、5952c76。 |
| 源掩码实际属于谁 | ch4_source_mask_ownership_01/、ch4_semantic_mesh_control_20261212_a/results.json | 场景语义实例与任务合法清单的差别，原深度与 mesh 重合。 |
| 新起点预测登记 | ch4_source_views_20261211_h407/、ch4_blind_qwen_h407_20261212_a/、ch4_live_20261211_a/prospective40701/ | 407 新起点、源端公开和动作锁定后真实机位解封，代码 d45b9d4。 |
| Zhu 几何与真实相机 | ch4_live_20261211_a/gp_geometry_panel01.json、gp_geometry01/ | 七个现场的源 SHA、16 个后验场/网格、相机坐标、14 机位分数及数值一致性，代码 295c2d4。 |
| 原生前沿对准的闭环 | ch4_20261211_split/frontier_natural_ccc090e/ | 训练偏移 4 与 8，反序运行 shadow 和 align，500 步，核对前沿 真正到站与方向改变。 |

| 407 解封与动作池上限 | ch4_live_20261211_a/prospective40701/{choice_lock,evaluation}.json；{fit288,dev60,prospective407}_motion_ceiling.json | 判定同一目标、实际复核与动作成本；选择 SHA d4e751602ab82118fcee6569e13b1c242e00cbb048d38c19682097cabce0c442。 |
| 多视图后验与机器人部署 | ch4_live_20261211_a/instance_value01/{407_locked,407_measured_value}.json；{fit288,fresh60,new407}_geometry_transfer.json；linked_transfer01/ | 冻结模型 c1db6bf7e7c4efaa4488424aae7d4d9615e9cdbc2826a5291a9fc2b2c1f7e351。 |
| 252 条三种子机位状态 | ch4_special407_seed_cost_20261212_a/analysis/ALL_VIEWS.md | 6 个前缀、原轮廓提示、49 个已达有框机位和无框/未到达状态；代码 0d1e6ca。 |
| 历史原路线及检查 | ch4_historical_longitudinal_20a/；ch4_historical_longitudinal_{events,partial,weak_repeat,stats,replication}.json；ch4_historical_native_task_11/native_events.json | Nfvxx8J5NCo:56 原日志 448277–448283 及 t72 终局。 |
| 三尺度深度量化 | ch4_20261211_split/depth_dtype_assoc430dc62.json；dtype_station_stable0eef66f/ | 按合法、部分、零重叠来源核验范围。 |
| 目标点云空图准入 | ch4_live_20261211_a/cloud_handoff_{fit288,dev60,new407}/；research/chapter4/cloud_handoff.py | 真实 RGB-D、已测强框、三个共享种子、原点及单一近距规则消融。 |
| 版本条件 | ch4_live_20261211_a/version_agreement_terminal/row_0000.json、version_agreement_prefix/ep0_map_readout.json、route_probe01/ | t67 首个动作分歧。 |
| 返回点真实表面归属 | ch4_native_point_mesh_20261212_a/paired_v2/audited_cameras.jsonl、range_opportunity/；ch4_20261211_split/depth_ceiling_e512859/measurements.json | 三组 379 个实到机位按种子、深度一致性及独立场景正对照核验。 |
| 空点云原轨迹与局部决策 | ch4_live_20261211_a/historical_handoff01/{episodes.jsonl,summary.json}、landmark_replay01/、conditional_near01/ | 原全 2,000 的源事件、动作、Qwen 日志行、后续原生导航，以及 69 对空云与非空云的控制复放。 |
| 原位复核或移动的训练与前瞻选择 | ch4_live_20261211_a/source_weak_review01/、query_motion01/、prospective_query180_01/；ch4_dev180_source_20261212_a/registration/ | 训练冻结模型 SHA 3ceb2a9d30587d358f2181032d6b90f1a36a20539879856dd91978057a7a2388，新队列 SHA 55e20ae585ded3d9c4c85245c252f801f42f21b1d14ebe8345944ad537091d37。 |
| 批量原生基线 | ch4_canonical_2000_20261212/ | 原 20 场景、2,000 唯一原始行，登记 SHA abce80ddc3870cea5ed111b7c2b959bb5ed2bf3e445b6a3e6ac9b9019c13170a。 |
| 552 条原位/前进复核状态 | ch4_live_20261211_a/source_weak_scores01/{summary.json,new407_rows.json}、source_weak_review01/{completed.json,reviews/,requests/} | 原提示、源框、种子、请求摘要、原位接受和错误空间归属，含整场景自助区间。 |
| 开发床五个预定自然分支 | ch4_live_20261211_a/qk_bed_view_oracle01/{plan.json,各分支/attempt_001/record.json} | 仅把已有自然终局记录列入对照，五个机位属于有真值辅助选择的解释实验。 |
| 原轨迹前沿切换、摆动与实际视线 | ch4_historical_frontier_all20a/{summary.json,episodes.jsonl,windows.jsonl,context.json} | 原位姿、连续环标、真实动作、局部弱线索、原成功对照。 |
| 近距目标的等成本观测 | ch4_live_20261211_a/{near_views01/,near_view_reviews01/,handoff_scored01/} | 摄像机动作、可达性、RGB 与检测、表面点归属和历史配对。完成状态见各运行目录。 |
| 床、枕头与终点实例的区分 | ch4_live_20261211_a/{qk_camera_binding01/,qk_surface_evidence01/,qk_terminal_identity01/,qk_release_natural02/} | 原生观测张量、实际复核、实例掩码、点云准入，以及原生 STOP 到每个合法实例视点的测地距离。 |
| 自然普通探索的弱线索 | ch4_live_20261211_a/{natural_transfer40_01/,natural_transfer40_scored01/,natural_distance_audit01/} | 按场景哈希选 40 集，首个弱线索上冻结行动并核查原路线。 |
| 源掩码内饱和射线归属 | ch4_20261211_split/{range_owner_4836fec/,range_rays_truth_a0e816c/}、本地 runs/ch4_20261211_split/voxel_context_local/RAY_OWNERSHIP_RANKING.md | 像素归属、场景分组、动作不变对照和可改变最优命令的解析界限。 |
| 动作效用与概率分数审计 | ch4_open_loss_audit_20261212_a/results.json | 复核/移动的固定交换率、合法实例标签和遥测分数的不同评价对象。 |
| 138 条空云和匹配对照 | ch4_live_20261211_a/handoff_scored01/{episodes.json,summary.json,inputs.json} | 69 对来源、47 次局部导航、6 次条件恢复和 10 次原成功退化，可回溯原始行号与模拟器轨迹。 |
| 自然路线的 40 次配对 | ch4_live_20261211_a/{natural_transfer40_bound02/,natural_transfer40_scored02/,natural_distance_audit01/} | 原记录与新绑定并存，其中一集用原评估逐步查询距离的顺序修正绑定，选择与机位均保持相同。 |
| 弱框到物理位置的完整链条 | ch4_live_20261211_a/{weak_cloud01/,weak_cloud_scored01/} | 原位与前进一步的 435 条可测轮廓分开计数，每个轮廓三个采样种子，记录源合法实例、其他表面、无点和未知。 |
| 首检确认与后一次未复核写云 | ch4_live_20261211_a/{historical_review_reuse01/,review_reuse_cameras01/,review_reuse_verification01/} | 历史全量扫描、事前登记的 40 对、两次掩膜的双向深度重投影及在同一机位追加原生复核。 |
| 冻结后的独立泛化队列 | ch4_final_protocol_20261212_a/protocol.json | 独立 16 个场景共 192 行，原始身份及评价方案已登记，尚待冻结算法进入终局测试。 |
| 从看清到可以停车 | ch4_live_20261211_a/{oracle_stop_observation02/,stop_information_factors01/,near_view_local_navigation01/,couch_stop_figure01/} | 在实到位置用原 Habitat 动作、成功与 SPL 计量；将补看和原生局部导航单列。 |
| 自然弱线索对应的空间点 | ch4_live_20261211_a/{natural_weak_surfaces01/,natural_surface_summary01/} | 由原始动作恢复姿态，逐位核验真实深度和掩膜，区分不全的实例清单。 |
| 三维支持的两帧证据及真实写云 | ch4_live_20261211_a/{review_reuse_verification01/,reuse_surface_comparison01/,review_reuse_extension01/}、ch4_attested_boundary_20261212_b/ | 比较两种关联失效再复核以及全部复核；三集实际策略的写云入口控制。 |
| 零合法覆盖的实际语义 | ch4_zero_legal_semantics_20261212_a/results/audit.json、ch4_weak_source_semantics_20261212_a/results/audit.json | 高分和低分分开，只有通过校准且有明确像素多数的掩膜有语义结论。 |
| 前沿相机与 DINO 故障 | ch4_historical_frontier_arrival_review01/、ch4_historical_frontier_arrival_dino_cpu01/、ch4_historical_frontier_arrival_dino_validation01/、ch4_historical_frontier_arrival_dino_handoff01/ | 11 段真实转向、原路线、隔离同权重检测器、点云准入；保留工程修正的代价。 |
| 原生逐图全量基线与最终配对 | ch4_native_2000_20261212_a/registry.json、ch4_final_protocol_20261212_a/full_native_v2/protocol.json | 两份登记 SHA 分别为 ca0da4c8b2f94f15b1e628e9b76854e3a1c6db36c8532af8f3bd07234eb7bd89、77488e8b61425fd8c01386e8549b9cf85de3dd865a93b79a12805360a54e525e。 |
| 新 180 起点的冻结选位、真复核与弱框代价 | ch4_live_20261211_a/query180_scored01/summary.json、ch4_dev180_source_20261212_a/evidence/view_evidence.jsonl、ch4_attested_fresh180_20261212_a/effects_v2/measured.json | 逐源逐机位证据 SHA 为 80a6f4c4f3aaf832dceb5f6cf7efd16e2485141cacf90ee3325e31a4e373df29，114 个原生请求。 |
| 椅子原位、地图朝向及同成本原路线 STOP | ch4_historical_frontier_arrival_oracle_stop02/XB4GS9ShBRE_19_149.json | 四条分支含原始 500 步终局和三条真实 STOP，实到 RGB 核验。 |
| 原 2,000 条路线的七种 STOP 单因素干预 | ch4_live_20261211_a/{historical_stop_census01/,historical_stop_scored01/,original_stop_figure01/} | 逐集、逐策略的首个触发时刻、原 stdout 行、SPL、距离、配对转移、场景重采样。原生普查汇总 SHA 为 3b979e9a7817b0b826245ccbc3dd82660b7563291d47d546a8f23b02764fa9de。 |
| 未进停车范围的原路线与匹配成功对照 | ch4_live_20261211_a/route_visibility_envelope01/design.json | 分层 64 个失败源；55 个成功对照严格同场景、类别、运行版本，最近相差最多 0.25 m，9 个未匹配失败也保留。 |
| 写云复核全组、原始深度与实际高度 | ch4_live_20261211_a/{review_transfer_census01,depth_provenance01}/summary.json | 双帧 342 对；冻结空间关联在原始深度与补洞深度间变化 1 对。 |
| 25 cm 单元覆盖真实掩膜的空间精度 | ch4_live_20261211_a/voxel_contour_footprint01/{design,rows,summary}.json | 3 档分辨率、8 个网格相位、原图投影逐点自检，保存每张图的掩膜身份、样本数及视野外比例。 |
| STOP 模型的自然迁移与真实配对 | ch4_20261211_split/{stop_feature_check53a105a,stop_transfer_score56655f8,stop_same_position5555e0c}/，ch4_live_20261211_a/stop_readout_interventions02/ | 预测文件在原位置真值解封前冻结；追加的 STOP 干预逐集保留原始与替代终局。 |
| 固定位置实转及相同行动预算的原路线 | ch4_live_20261211_a/{route_visibility_scored01,yaw_budget01}/summary.json | 实测可见性、源图、前缀与等额行动，另列原路线先结束和实例清单不全。 |
| A 帧原始表面的跨视角传递 | ch4_live_20261211_a/crossview_voxel_refinement01/{design,rows,summary}.json | 全部 342 对中 324 对有 A 帧原始有效深度。四种表示共用 A 帧采样点与 B 帧掩膜、量程和遮挡判定，保存逐对的错误接受与错误丢失。 |
| 当前框与历史表面的相机决定 | ch4_live_20261211_a/{route_memory_yaw01,route_memory_scored01,route_memory_controls01}/ | 119 个登记时刻、118 个可绑定；逐集记录近期表面时间、三个方案的实际动作、普通等成本动作、实例可见性、IoU 及不完整项。 |
| 找沙发时恢复已失去的视野 | ch4_live_20261211_a/route_memory_figure01/evidence.json | XB4GS9ShBRE:98，t=37。三张图重新渲染，RGB 与深度各自的 SHA 都与评分时相同。[实拍对照](figures/route_memory_observation.png) |
| 对象写云争议后的下一次自然观测 | ch4_live_20261211_a/{pending_review_followup01,pending_review_scored01}/ | 全部 121 项有入组清单；两处补回的合法匹配均为 wcojb4TFT35 场景实例 340，另两处零重叠表面被再次肯定。 |
| 四组新的自然终局配对 | ch4_online_memory_pilot_20261212_a/ | 登记行、两套新轨迹、逐帧动作和请求、首次实际分叉、原生 STOP 和终局按场景可复算。每个 offset 有独立记录；队列提交不进入完成数。 |
| 第一组是否到达同一个床实例 | ch4_online_memory_pilot_20261212_a/terminal_instances01/terminal/000.json | 两臂在自然 STOP 时均只满足实例 492 的官方观测位置距离条件。早期掩膜只与 492 部分重叠。 |
| 第一组反向单步对照 | ch4_online_memory_direction_20261212_a/ | 首个结果出现后登记的单一方向对照，独立保存，排除在四个预定配对的统计之外。 |
| 自然终局效果与同等转向成本对照 | ch4_online_memory_pilot_20261212_a/readout_direct/results.json；ch4_online_memory_direction_20261212_a/comparison.json | 4 对完成。首对 t14 前向／右向／左向均成功，分别 217／114／241 步。 |
| 短时视觉证据与后续进入接近 | ch4_online_memory_pilot_20261212_a/{first_pair_bed_plate01,followthrough_semantic_direct,natural_pair_paths_000_01}/ | t16 回看组重新看见床 492，对照无合法像素。首次确认并接近发生在 t91 和 t204。 |
| 沙发同向消费的可辨识备选动作 | ch4_online_memory_pilot_20261212_a/consumed_opportunity_008_01/audit.json | 原路线 t18 消耗机会但动作一致，t20 是最早可以产生实际分叉的位置；剩余时间步共用同一线索。 |
| 找沙发的弱线索实例身份 | ch4_online_memory_pilot_20261212_a/sofa_source_geometry_008_01/{sofa_source_geometry.json,command.json} | 掩膜三维点距相机 1.690 m，扩框后距最近合法实例边界仍至少 7.843 m，框及表面都可排除为本集合法沙发。 |
| 找沙发 t20 同机位左右各转一步 | ch4_online_memory_pilot_20261212_a/consumed_view_008_03/views.json | 五个原生机位的 RGB、深度均绑定。t17 全幅无合法沙发，重算掩膜 5512/6598 为凳子。t20 左转和右转后的目标像素及框数均为零。 |
| 房间图异色与任务房间分量 | beliefmapnav_failure_research/chapter4/room_panel_context_20261215_a/audit.json、room_score_map_20261215_a/results.json | 两分支各自核验。p53SfW6mjZe:50 的 t209 和 t266 是同一地图位置，来自二维调试图。软评分来自另外 12 个实测两帧机位。 |
| 原版队列停机 | ch4_p0_control_20261215_231759/{stop_native_2000,baseline_stop_audit}.json | 303 个唯一完成记录，另有用户中止的 39 步轨迹。 |
| P0-1 首轮 | ch4_p01_surface_20261215_a/evidence/{plan.json,rows.jsonl,model.json,summary.json} | 24 对弱框可三维关联，其中 17 对两帧与合法实例均零重叠。 |
| P0-2 启动核验 | ch4_p02_dev16_20261215_a/{protocol,registration,service_identity}.json 与 ch4_p0_control_20261215_231759/{p02_startup_trace,p02_environment}.json | 第一集主动臂 t2 与 t14 相同的传感器输入，t12 与 t13 实际左转。终局对照另计。 |
| P0-2 共卡续跑 | ch4_p02_dev16_gpu2_20261216_a/{launch_supervisor,transfer,protocol}.json 及 resume_gpu2_20261216_a/{verified_prior,matched_prefix_024}.json | 前两组比较通过复算。第三组匹配的前 24 步观测摘要与返回动作一致。GPU 3 旧中断记录只供技术核对。 |
