# BeliefMapNav 系统机制审查

审查日期为 2026-12-01。论文使用用户提供的 20 页 arXiv:2506.06487v1，SHA-256 为 `88a9c2ce82325ebacd33c2546cf7a168a95270afbdaad71061025c3f0581cc05`。以下文件行号均指发布提交 `c9800d09c2e0f0203a0efbee976d421afade7456` 的 Git 对象。读取命令为 `git -C tmp/BeliefMapNav-official show <提交>:<文件>`。同名工作树中 `slam.py`、`itm_policy.py`、`openai_api.py` 有未提交差异。本文的公式与分支描述属于论文和发布提交的证据，关联到某个历史 worker 时需核对实际文件及配置。 [论文](https://arxiv.org/abs/2506.06487v1) · [固定提交](https://github.com/ZiboKNOW/BeliefMapNav/tree/c9800d09c2e0f0203a0efbee976d421afade7456)

## 决策入口与数据流

上游 HM3D 配置选择 `HabitatITMPolicyV2`。导航层每步接收 RGB-D、三维 GPS、指南针和目标类别。Habitat 类将六类目标 ID 依次译为 chair、bed、potted plant、toilet、tv、couch，缓存相机外参与二维机器人坐标。体素地图使用包含楼层高度的外参，目标点云和每层障碍图使用相对层内坐标。视觉 SLAM 更新在检测和目标关联之前发生。同一帧的 VQA 裁决、检测框和检测分数并未作为本次 SLAM 更新的输入。 [配置 L65](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/config/experiments/vlfm_objectnav_hm3d.yaml#L65) · [Habitat 适配 L166–276](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/habitat_policies.py#L166-L276) · [V2 单步入口 L718–734](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L718-L734)

```text
RGB-D、外参、目标类别 → 多尺度 CLIP、SAM2 → 体素特征与历史观测质量 ──┐
RGB-D、RedNet、楼梯检测 → 当前楼层障碍图 → frontier 集合 ─────────┼→ 四方向收益 → 路线排序与滞回 → 探索目标
目标类别 → 房间、区域、邻物和目标名称的文本嵌入 ─────────────────┘
RGB → YOLOv7 / GroundingDINO → MobileSAM、VQA → 点云过滤与融合 → 物体目标
楼梯状态、俯仰复位、初始化、有效物体目标、探索目标 → 动作选择 → Habitat 步进与测量
```

这里有两种会影响去向的空间证据。稠密体素层积累与目标相关的环境语义和相机观测质量，主要给 frontier 排序。类别点云保存通过检测链路的物体位置，可以直接接管导航。判定“历史证据丢失”时应指出证据抵达了哪一层、何时删除、下游能否读取，以及当时哪个模式持有动作控制权。

## 从观测到逐层体素信念

1. **三种尺度与评分。** 论文 §3.3、附录 A.1–A.2 使用场景、区域、物体三层，根据实例数、空间体积和点密度保留局部最合适的表征。发布实现整帧运行 SAM2，按区域统计其 mask ID 数；对 1×1、2×2、4×4 共 21 个图块提取 CLIP ViT-B/32 表征。记实例数为 n，体积为 V，密度为 ρ。论文场景评分为 0.05V+0.1n，区域为 2n/V+0.01ρ，物体为 ρ/n。代码分别采用 n/20+V/10、2n/V⁰·⁶+√ρ/100 和 ρ/n，并乘像素偏轴权重后逐层取最高分。对同一体素和同一层，只在新评分更高时更新特征索引。每层存储的是选中的表征，跨帧加权重复支持不能从该索引读出。 [特征提取 L124–220](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/slam.py#L124-L220) · [评分与更新 L886–1078](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/state.py#L886-L1078)
2. **文本先验。** 论文 §3.3.2–3.3.3 以语言模型产生地标和权重，再用文本—视觉相似度形成体素先验。每个体素的加权分为 b(u)=Σᵣ αᵣ maxₗ cos(eᵣ,vᵤₗ)，目标名称也在和式内，权重为 1。代码 `CFState.compute_sum_similarity` 按此执行。HM3D 六类的文本、相关性和最佳观测距离已写入字典。目标为 couch 时距离区间为 [1,3] m，toilet 为 [0.7,1.5] m。该区间用于计算几何观测质量，并未生成围绕当前实例的相机位置。 [先验与距离 L89–161](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L89-L161) · [相似度 L854–872](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/state.py#L854-L872)
3. **观测质量记忆。** 根据论文附录 A.4，体素的剩余可观察价值由历史最佳视角决定，即 vₜ(u)=1−maxₖ≤ₜ Cₖ(u)。代码将深度反投影，按类别距离及水平、垂直离轴角计算 C=C_d C_yaw C_pitch，入库时取最大历史 C。距离项在区间内为 1，区间外按最近端点的距离平方衰减。调用前深度被转成整数，实际深度尺度与量化对边界的影响值得在同一帧复核。这一输入不含该体素是否曾被检测为目标、被遮挡的目标面积、VQA 结果或独立观测次数。在物体只有一部分进入图像的情况下，几何质量可能高于实际识别质量，须用语义真值和检测响应标定这种偏差。 [质量函数 L524–588](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/state.py#L524-L588) · [更新 L957–1026](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/state.py#L957-L1026)
4. **Frontier 方向收益。** 论文 §3.4 将 b(u)v(u) 在视锥内累加，为未知体素增加 0.01 权重，取四个水平朝向的最大值。上游在候选位置、相机高度、当前机器人楼层下射线投影，筛选 relative height 0.2–1.8 m、遮挡深度及 TSDF。语义收益约为 1.5Σ(1−C_hist)·B_view·C_new_distance，未知收益为 0.007×查询到的未知体素数。B_view 在当前候选视锥内将 b 的平方按端点缩放，端点相等时保留原值。新视点观测质量此处只含距离项。分值依赖同一视锥内的其他体素和视锥体量，跨视点的数值比较需要保留分项。论文与实现都有启发式的可观察性权重，分数没有逐视点实验校准。0.25 m 为配置分辨率，50,000 为初始化的 block 数，可增长。实际图像尺寸和深度范围来自 Habitat 传感器配置。 [收益计算 L1431–1638](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/state.py#L1431-L1638) · [权重 L294–299](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/slam.py#L294-L299) · [地图配置 L62–72](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/config/openspace/build.py#L62-L72)

## 目标检测、候选关联与历史记忆

| 传递环节 | 发布代码的执行条件 | 对证据解释的影响 |
|---|---|---|
| 获取候选 | `BaseObjectNavPolicy._get_object_detections` L566–589。COCO 类先查询 YOLOv7，按类别与阈值过滤。过滤后无框时用 GroundingDINO 补查。另行查询 stair。配置类默认阈值 0.8 / 0.4。 | 服务名中的 DINO 无法证明所有目标框都来自 DINO。“未看到框”可能发生于多处分支。 |
| 同帧筛选 | `_update_object_map` L669–721。满足 2–3 个框、未靠近已有目标、double_detect 开启时，MobileSAM 给轮廓着色，VLM 选择颜色；无法匹配颜色时默认第一个。该支路重置点云并重新验证。 | 抽样应包含单框与多框、拒绝与接受。VLM 图片文件名中的 counter 按 episode 递增，多次颜色选择可能覆盖同一证据文件。 |
| 关联与 VQA | L722–805。已有点云时比较新点云与已有目标云的平均 XY 距离，差值 >1.5 m 触发另一次核验。使用 VQA 时首检也需裁决。拒绝会跳过本次入库。 | 以类别维护合并点云，源码没有稳定逐实例候选 ID 或每个假设的时间序列概率。VQA 返回 yes 仍可能入库失败。复现的解析拒识需与模型语义性拒绝分开。 |
| 掩膜与建云 | `too_offset` L837–858 在掩膜完全位于外侧四分之一且接近 5% 图边时拒绝建云。`ObjectPointCloudMap._extract_object_cloud` 腐蚀、最多取 5000 点、DBSCAN (ε=0.2, min_points=100) 后保留最大非噪声簇。若最近三维点距相机 <1 m，非 toilet 类不更新。 | 可见、检测、VQA、边界过滤、空点云和入库是不同事件。祖先步骤成功无法证明后续步骤成功。对近距离 sofa 的假设有明确可检查的分界。 |
| 保存、删除、选点 | `ObjectPointCloudMap.update_map/update_explored/get_target_cloud/get_best_object` L32–142。近量程可信点优先；低可信观测组用随机标记，在其点进入半量程视锥时整组移除。可信云能跨帧保留。目标点取较近点并带滞回，小于 0.1 m 的变化被忽略，距目标 >2 m 时小于 0.5 m 的变化也被忽略。 | 下一帧框消失不会自动清空已有可信云。出现过轮廓后转去别处，须检查首次是否入库、低可信点是否清理、目标是否被禁用、决策是否由楼梯状态接管。 |

[检测与掩膜入口](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L566-L816) · [目标点云与过滤](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/object_point_cloud_map.py#L32-L220)

## 探索、主动观测与局部执行

深度点云在每层形成障碍与已探索面，地图融合 RedNet 楼梯类及开放词汇 stair 检测。楼梯区域、膨胀障碍、小洞填充和最大外轮廓共同影响可导航面；`detect_frontier_waypoints` 在可行区域与已探索区域的边界取点，并施加面积阈值。探索中先剔除已禁用与不可行点，无点时可能重新初始化本层、检查楼梯、收紧搜索条件或直接 STOP。楼梯状态机本身可以触发俯视、仰视、靠近、攀爬和切层。显著高度变化或反向行走均可属于必要通行。 [楼层地图](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/map_utils.py#L299-L397) · [Frontier 提取](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/obstacle_map.py#L155-L170) · [无点处理](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L177-L278)

**四方向评估和实际相机朝向是两种变量。** `BaseITMPolicy._get_max_information_gain` 对每点测试 yaw 为 0、π/2、−π/2、π。最佳 yaw 保存在 `gain_dict`，路径排序器和 PointNav 只收到 (x,y)。在这一入口能识别到主动选择预期观测收益较高的 frontier 和初始化环视，找不到由弱目标证据触发、生成绕目标备选视点、动作执行后以增量证据退出的独立验证状态。VQA 询问使用当前 RGB，未要求相机换位。把 `look_up` 或 `look_down` 统计为“主动观察目标”会把楼梯处理混入。测试“有效观测机会丢失”应记录最佳预测朝向、进入视点邻域时实际朝向、目标可见面积和真正获取的增益；单凭图上箭头无法建立这个事件。 [候选 yaw、排序输入和最终坐标](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L337-L479)

**全局排序与局部导航。** 论文 §3.5 及附录 A.5 目标为 Σᵢ P_obs(fᵢ) Σₖ≤ᵢ d_A*(fₖ₋₁,fₖ)。上游 `SA.infer` 采用模拟退火，400 条路径，初温 10、终温 5.5、冷却 0.97。目标函数的实现把终点增益归一化后加权每条欧氏边，按访问序号乘 (n−j)·0.95ʲ，j 从 0 起，n 为 frontier 数。两前沿之间未查询障碍图上的 A* 路长。上一次目标若仍在排序前两位或有 0.5 m 内匹配可继续沿用；近处卡住 25 次或保持计数达到 80 时登记不可行。普通 frontier 上 PointNav 请求 STOP 会被改为前进并登记不可行。PointNav 随目标变化大于 0.1 m 重置隐状态，用深度和极坐标目标确定动作。于是“本步全局第一名”“实际选定点”“最终动作”可以不同。 [路径代价 L111–176](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/planner/SA_inte.py#L111-L176) · [滞回与循环检查 L415–479](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L415-L479) · [PointNav L591–627](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L591-L627)

**状态接管与终止。** `BaseObjectNavPolicy.act` 每步先确认或清理物体点，再处理楼梯优先分支、俯仰归位、初始化，之后才决定 navigate 或 explore。物体目标离历史禁用点 <2 m 时可清空整张物体点云；距目标 <2 m 且处于导航时计数，超过 20 则将目标列为无效；已有禁用历史的分支还检查尝试总数 >80。目标距离 <1 m 时，若距离 ≤0.6 m 或与保存的距离相差 <0.1 m，直接 STOP，否则强制前进。正常较远位置使用 PointNav，默认 stop_radius 0.85 m。策略度量的是估计二维表面点距离，Habitat 成功测量使用环境中的目标协议。要判断错误 STOP 须取得实际 STOP 动作与环境终态距离。探索耗尽也会返回 STOP，未必设置 `_called_stop`；初始化步数和超时必须读取实际 worker 配置。 [选择、禁用和终止 L252–492](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L252-L492) · [初始化 L196–203](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/habitat_policies.py#L196-L203)

## 两项可复现的实现检查

直接从固定提交加载经 SHA-256 核对的三个数值函数及循环检查类。CPU 使用 NumPy 实现 `cp.zeros`，不调用退火采样、感知模型或模拟器。

```powershell
python beliefmapnav_failure_research/scripts/probe_upstream_planner.py tmp/BeliefMapNav-official
```

| 输入 | 本次结果 | 解释与边界 |
|---|---|---|
| 当前点 (0,0)，A=(1,0)，B=(3,0)，收益依次为 0、1、2；二维路径无朝向 | `abs_angle(0,0,'rad')` 返回 π。先 A、先 B 两个顺序在发布代价下分别为 22.20、21.55；只将旋转成本置零，两者分别为 2.45、4.425。 | 因为源码把取模后乘 2 写作 `% np.pi*2`，填入零朝向仍向每条边添加 10。该项与终点收益相乘，可翻转路线偏好。同一例把所有收益置零，9 个矩阵元素中有限值为 0。是否在历史轨迹触发需逐步数据。 |
| 先登记状态、动作和两个收益，再以相同数组和值调用 `check_cyclic` | 返回 False | `StateAction` 自定义哈希但沿用对象身份相等性，每次构造新对象。不可行点列表、滞回和楼梯脱困仍有各自逻辑。此探针只验证发布代码的此项循环检查。 |

这两项属于发布实现层。科研分析可以从日志中查找边界条件或复演同一帧的排序；合成坐标上的成本翻转无法给出受影响的 episode 数。 [算术实现](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/planner/SA_inte.py#L111-L157) · [循环检查实现](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/utils/acyclic_enforcer.py#L8-L29)

## 调试图、运行日志及失败标签的含义

| 资产或字段 | 能直接认定 | 最容易误读的环节 |
|---|---|---|
| `final_result.txt` | 原始逐集进度、规则标签与传入的标量测量。Trainer 使用步进前 current episode 标识对应刚结束的集次。 | 发布实现 L297–299 只写标签和指标；单凭这两行不能给成功样本定身份。用分片实际顺序和数据加载器枚举重建，失败 stdout 锚点及视频 manifest 交叉核对。 |
| `Step / Mode / Action` | 上游策略打印的决策步与拟执行动作。训练器另将动作送入 `envs.step` 并接收终止状态。 | 一步信息合并了动作前的策略缓存与步进后的环境指标；意外终止、重试或缺帧需要单独核对。 |
| `merge_images/<task_num>/<step_num>.jpg` | 前两列为处理后的 RGB 和当前障碍图，有足够语义状态时还拼接俯视分数、不确定性、语义收益等图层。叠加标题含 target、last_goal、mode。 | 在已有数字目录最大值上继续编号，重置时递增 task_num。step_num 是写图分支计数器，早退可跳过决策步，写图返回值没有检查。可读框/轮廓依赖通过门控的 `_object_masks`。渲染的历史 last_goal 在近距离 STOP 或其他分支可与当前选点不同。 |
| frontier 图上 `info/e/s` 与箭头 | 被绘制的最佳方向及总收益、未知收益和语义收益的整数截断。 | 箭头代表渲染的最佳视向；画面中不能还原其余三方向、完整排序及切换原因；非探索步的 gain_dict 可能来自较早的探索步。图层上的全局体素归一化与逐视锥计算不同，高度还经过投影。 |
| `target_detected` | 当前目标类点云非空。 | 最后一帧为 0 不排除之前存在检测或点云。 |
| `false_negative`、`false_positive` | 前者要求终态目标云为空且二维 fog-of-war 与膨胀 10×10 像素的目标框掩膜相交。后者取策略记录的 nav_goal 投影到二维目标框外，或索引越界。 | 无逐帧语义可见面积、实例真值匹配或 VQA 准确性检验。 |
| `never_saw_…`、`timeout_true_positive`、`bad_stop_true_positive` | 第一个标签还利用 traveled_stairs、is_feasible 两项代理量。后两项依据终态点云、二维投影与内部 stop_called 区分。 | traveled_stairs 表示整集高度极差 >0.9 m；该字段不能证明必须换层或实际完成爬梯；timeout 标签未独立核查步数等于上限。 |

源码依据见 [结果写盘与步进](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/utils/vlfm_trainer.py#L210-L300)、[末态规则](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/utils/episode_stats_logger.py#L44-L110)、[图片内容与编号](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L483-L649)、[高度极差](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/measurements/traveled_stairs.py#L31-L38)。

## bxsVRursffK / 16 的机制对读

该定向案例来自主评估中的 `worker_gpu2_v2_idx218/shards/0650_0850/attempt_001`，运行内编号 80。证据定位为该目录的 `stdout.log` 行 188959–189003、189745–189751，`final_result.txt` 的第 80 条记录，以及 `merge_images/80/`。已有视频是 `bad_stop_true_positive/bxsVRursffK_ep16.mp4`，抽查清单显示 188 帧；下表中的数字指日志 Step。 [视频清单](./diagnostics/manifest_pilot_dec01/video_pilot.csv)

| 时间 | 实际记录 | 对解释的约束 |
|---|---|---|
| 101、102、104 步 | 目标 toilet 的点云更新链路运行，查询结果为非空，模式为 `get_close_to_stair`。 | 已有内部目标表示和楼梯模式在同一决策周期共存。仍需点云增量和身份，才能判断每一帧是否新增了正确实例的点。 |
| 187 步 | 模式 `navigate`，动作 STOP，策略报告 `cur_dis_to_goal=0.4253191262268082` m。该集终态 `distance_to_goal=3.904545783996582` m，标签为 `bad_stop_true_positive`。 | 已出现近距停止与环境测量相距甚远的现象。终态标签只表示旧规则检查的二维导航坐标落入评估目标框且内部 stop_called 为真。 |

**楼梯动作的控制权。** 发布分支在选动作前调用 `_get_target_object_location`，然后判断 `_climb_stair_over`；楼梯流程未结束时按楼梯状态选动作，在进入普通模式后才检查 `goal is not None`。当 `_get_close_to_stair` 找到楼梯 frontier，它给局部策略传入楼梯相对坐标；该子函数也可能在楼梯点为空或被禁用时委托 `_explore`，因此模式名只证明进入该处理分支。单帧目标证据消失没有解释已经观测到的“点云非空、动作由楼梯分支接管”两件事。 [优先级 L238–325、444–483](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L238-L483) · [楼梯接近委托及动作 L1213–1295](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L1213-L1295)

**跨层缓存和两种距离。** 上游为每楼层切换障碍图，类别目标云却只有一份，没有楼层键。`HabitatMixin._cache_observations` 对物体建云使用固定相对相机高，对体素 SLAM 使用加上 GPS 高差的相机高。`get_best_object` 对目标云按机器人当前 XY 选最近点并施加滞回，近距停止只比较该估计点与机器人 XY。跨楼层 XY 重叠、墙体分隔、错误点云或无可站立视点都可能使这种距离很小。Habitat-Lab 0.2.5 的 ObjectNav 默认配置则将当前位置到所有目标的合格视点集合取最短测地距离，要求环境 STOP 且距离严格小于 0.1 m。两距离相减不能估算三维投影误差。该集是否真的跨层、测地绕行、认错实例、曾正确发现但随后改选，均需真实姿态、目标点云对应的语义实例、合法视点与导航网格。 [跨层切图 L990–1028](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L990-L1028) · [两种外参 L232–269](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/habitat_policies.py#L232-L269) · [Habitat 距离实现](https://github.com/facebookresearch/habitat-lab/blob/17ec6b3c1d6e0f71d2834e62b52a308b567ad843/habitat-lab/habitat/tasks/nav/nav.py#L961-L999) · [ObjectNav 默认测量](https://github.com/facebookresearch/habitat-lab/blob/17ec6b3c1d6e0f71d2834e62b52a308b567ad843/habitat-lab/habitat/config/habitat/task/objectnav.yaml#L37-L41)

**终态标签的额外不确定性。** 上游 `_get_policy_info` 提供给失败分类器的 `nav_goal` 是 `_last_goal`。普通 `_pointnav` 会更新它，直接近距 STOP 和直接调用局部策略的楼梯分支都没有同步这项缓存。于是图题和终态框内检查有机会读到较早的导航点。目前没有证据证明本集旧坐标与实际停止依据的目标点相异。需要在同一时间步分别记录 `_last_goal`、当前物体目标坐标、进入局部策略的目标及测地距离最近的真值视点。 [策略信息与缓存 L519–540、603–608](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L519-L608) · [标签投影 L84–110](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/utils/episode_stats_logger.py#L84-L110)

这个案例支持“楼梯状态与已接纳的目标证据并存”和“内部近距停止未满足评估条件”。提早让位能否恢复，优先取决于第一个可中断周期中的候选实例是否正确、当时有无可达的合格视点。可先进行不改动作的离线实例及测地核验，再确定是否值得做单因素的楼梯抢占配对复跑。

## 研究上可证伪的分歧

- **算法层。** 最佳历史几何观测质量是单调记忆。验证应在同类、相似距离和视角下比较语义真值面积及遮挡不同的帧，统计“模型估计高质量、真值可见但识别失败”的比例，同时比较后续重访与恢复。若质量与识别可靠性吻合且重访无益，削弱该机制解释。
- **模块协同。** 四方向收益通过最大值影响平移目的地，但最佳 yaw 不作为局部动作目标；候选导航则依赖另一路点云的准入。验证应记录从框、VQA、几何筛选、目标云到实际模式接管的逐次转换；确认弱证据是否未被采用、是否有可达的补观察视点，以及采用后会付出什么代价。
- **实现层。** 已验证的排序算术与循环检查问题应作为解释相关数据的混杂因素。可在原始决策快照上分别回放实际代价和替代代价，记录排序翻转及实际选点变化，之后才考虑轨迹干预。
- **复现层。** 本地 worker 启动脚本开启 VQA、设步数上限 500。已存补丁承载初始化旋转数变化、模型端点、VQA 格式解析；v2 可把不可解析文本按否处理。这些差异可改变候选接纳及探索起点，应按 shard 检查实际部署及触发频次。几何真值、不同楼层和导航网格可达性应单独作为离线解释因素。
- **论文自身的先验。** 附录 A.7 将作者 HM3D 失败归入检测、异层、同层未找到等类别。其百分比来自作者实验。这里的版本、检测服务、VQA 和失败标签代理量均需独立核对，现有案例的因果贡献须在配对干预后估计。
