# 阶段 C 模块归因的源码判据

2026-12-03。原轨迹的同一个外观可以来自不同分支。本审查从对象检测到环境动作沿调用栈逐步定位，尤其区分“没有前沿可以排序”“选错前沿”“前沿选对但没走到”和“走到了却没向目标看”。

## 版本与证据范围

主评估启用的是 `HabitatITMPolicyV2`。本次在本地按 LF 规范化文本逐一核验下文使用的十个文件（策略基类、ITM、Habitat policy、两种地图及其更新器、OpenFusion state、SA、循环检查、几何工具），SHA-256 与固定发布提交 `c9800d09c2e0f0203a0efbee976d421afade7456` 一致。`itm_policy.py` 的本地模型端点设置按已有补丁在内存中还原后比对。下文行号均指发布版本。历史部署包含 Qwen 复核及解析、初始化由 13 改 12 次左转等差异，涉及相关阶段的统计需分开早期 9 集、v1 的 101 集和 v2 的 1890 集。运行目录当前文件、历史部署清单和逐请求服务状态的证据等级见[版本审计](../baseline_version_audit.md)及[发布文件指纹](../upstream_reference.json)。

## 感知、地图和目标决策的接口

| 源码能判定的机制 | 对真实 Episode 怎样判别、怎样推翻 |
|---|---|
| **检测 → 复核**。COCO 目标先按类和阈值筛 YOLO，过滤后无目标才尝试 DINO；楼梯另走检测。常规分支中已有点云时用新云与已存云的 XY 均值比较，超过 1.5 m 触发复核；首次复核也可触发。多框比较另有 2 或 3 框、近距及 `double_detect` 条件。| 用原帧中目标实例可见面积、原始框、过滤后框及同实例掩膜，区分根本没看到、可见但未报、报错实例和被复核拒绝。贴边沙发的目测只能作为取样线索。多框比较一旦选完颜色会预先清空旧地图，再复核所选框；实际丢失正确旧候选还须见旧云身份及后续否决或建云失败。[检测、颜色比选及确认](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L566-L814) |
| **复核通过 → 建云**。首次 yes 在偏边或空云过滤前就把 `fist_detect` 置为假；在普通分支，下一次若仍无存云，`same_detected_object` 初值为真，因而可以跳过 VQA。对象叠加 mask 也先于策略偏边过滤写入。云投影含掩膜腐蚀、最多 5000 点抽样、DBSCAN；非 toilet 类的最近保留三维点距相机 <1 m 时拒写。| 记录框身份、VQA 是否调用及答案、偏边判定、聚类后点数、最近点距和写入增量。可分别验证“正确近物体拒写”和“早一次 yes 为后续另一框打开准入”。`update the object map` 位于普通分支偏边过滤前，带下划线的 `update the object_map` 位于多框分支偏边过滤后、实际写云前。两句都无法证明新增点数大于零。[策略准入](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L718-L814) · [点云写入与提取](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/object_point_cloud_map.py#L32-L164) |
| **建云 → 动作可用目标**。`have the target object? True` 表示此处目标类云非空，允许全部是旧点。接着 `update_explored` 会按三维距离与水平视锥移除进入半深度范围的低信任点组；一个组中任意一点满足即可移除该组。该判据未测试当前深度遮挡和垂直视角。再往后，目标 XY 落入任一已禁用目标 2 m 邻域时清空类云且此分支无专门打印。| 将时序拆成旧云、写后、清理后、黑名单后四个快照，给来源框和被删组留 ID。若完整候选在动作前仍存在，应转查调度；若从无真实实例点，所谓“正确历史证据遗忘”缺前提。跨楼层地图切换也要核对实例高度、当前楼层和黑名单的 XY。障碍图有楼层键，类别云和该黑名单没有对应的楼层键。[清理与可信点筛选](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/object_point_cloud_map.py#L103-L142) · [视锥判据](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/utils/geometry_utils.py#L91-L118) · [目标禁用逻辑](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L250-L307) |
| **体素信念 → 定向观察**。OpenFusion 按尺度融合特征、保留最佳历史观测质量，并据此计算视点的语义与探索收益。返回可导航物体坐标的是另一份类别点云。每个前沿评四个水平朝向，最佳朝向留在 `gain_dict`；送入排序和 PointNav 的只有 XY。相机俯仰也由楼梯或姿态复位分支触发。| 将同一候选的四向预测收益与实际抵达朝向、观察到的实例面积、后续是否形成有效目标云相连。未抵达时先查改选／控制。抵达且视向相符、已有充分像素时优先查检测及准入。可用重复观测检查几何质量升高后，同一实例的可辨识性是否也提高。仅有地图颜色或 LOOK 动作不能确认进行了目标复查。[体素更新](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/state.py#L921-L1078) · [预测收益](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/openfusion/state.py#L1431-L1638) · [四方向归约与规划输入](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L337-L479) |

## 前沿、楼梯与底层执行的四个决策位置

| 决策位置 | 可复查的具体分歧 |
|---|---|
| **1. 生成与过滤** | 楼层地图从深度、障碍膨胀、楼梯掩膜及可行区域更新已探索面，只保留最大外轮廓并填充，边界提取还有面积阈值。策略先剔除本层 disabled 点，再按精确 XY 剔除策略的 infeasible 点。后者在 Episode reset 清空，切楼层仅切换障碍图。相近但不相同坐标可能逃过过滤，同 XY 不同楼层可能相互影响。至少保存原始前沿、两轮过滤后的集合及其楼层，并抽取机器人所在连通分量。离线用导航网格核验同一被移除点能否到达、附近是否有可见新区域。存在候选也不意味着值得选。[生成](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/map_utils.py#L355-L397) · [面积过滤](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/mapping/obstacle_map.py#L155-L170) · [前沿过滤](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L146-L195) |
| **2. 评分与访问顺序** | 有普通前沿才调用收益／模拟退火。论文 §3.5 的 A* 路长在发布代码中为两点欧氏距离；折墙或跨窄门时可低估通行成本。实现另有已验证的旋转代价算术问题及循环检查对象相等性问题。应对同一组实际前沿分别替换距离项、旋转项，保留收益与随机路径提案，逐级比较路线首点、滞回后选点和第一动作。若变化只到排序表而未到最终选点，就没有这一步由排序改变动作的证据。现有合成例足以触发成本排序翻转，尚无真实 Episode 次数。[代价函数](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/planner/SA_inte.py#L111-L176) · [已执行的合成探针](../system_analysis.md) |
| **3. 承诺、切换及终止** | 新路线前两名中若有上一步选点（允许 0.5 m 内追踪），可继续沿用。保持计数达 80 或近处停滞计数达 25，记入 infeasible；本次剩余回退逻辑仍遍历本轮先前生成的排序表，所以刚写黑名单的首点本步仍可能被选，下一次才由过滤剔除。若出现精确日志 `No frontiers found during exploration, stopping.` 或 `In all floors, no frontiers found during exploration, stopping.`，本次调用已进入过滤后为空／全零哨兵分支，**该次 STOP 的动作路径没有执行排序器**。后一条仅检查依据优先楼梯方向选择的一侧楼层序列（可为空），无法当作已遍历场景所有区域的真值。此前选点如何影响当前位置与地图仍需追溯。[空集合处理](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L193-L278) · [滞回与实际返回点](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L415-L479) |
| **4. 动作归属及实体移动** | 顶层 `explore` 只在最终 `goal is None` 等条件满足后写出。即使刚打印云非空，本步也可能已被清掉。楼梯接近分支在楼梯点为空、近处长时间变化不足或局部 PointNav 输出 STOP 时可委托普通探索；两种禁用情况会打印同一句“disabled due to no movement”。反过来，普通探索无点时也可调用初始化或导航至楼梯。在普通已有前沿的分支，局部 STOP 会被改写成前进并登记不可行。须分别记录顶层模式、实际委托、传入 PointNav 的目标、局部动作、最终动作，再用相邻机器人位姿与碰撞量检验是否前进。测地距离不变也可能是合法转向，重复经过门口也可能是必要通行。[仲裁](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L305-L488) · [楼梯接近委托](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L1213-L1295) · [普通探索动作](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L230-L278) |

### 分支探针结果

在中层普通前沿为空时，设置上、下楼梯都存在且都未标记为已探索，上层标记为“本层已探索”，下层标记为“本层尚未探索”。直接运行固定发布的 `BaseITMPolicy._explore`，它打印 `In all floors, no frontiers found during exploration, stopping.` 并返回 STOP，向 PointNav 转发 0 个目标。只把本层 `_has_up_stair` 改为假，结果即变为向 PointNav 请求下楼梯点 (2,2)。函数正文指纹 `86d205ed9f215eaa44b16b7755aee1b6905fcf74c7b6e75f36d5a4f9df25cdb1`，两种预期输出均通过断言。这里验证了发布策略在给定输入下会漏查另一侧楼层。要算真实影响，还需找到历史状态同时满足这些标志、下楼梯可达且有尚未获取的信息的实例。[可重复探针](../scripts/probe_frontier_floor_exit.py)

```powershell
python beliefmapnav_failure_research/scripts/probe_frontier_floor_exit.py tmp/BeliefMapNav-official/vlfm/policy/itm_policy.py
```

## 用真实对照约束模块归因

首次到达协议停车半径的 127 个失败里，89 个记录顶层 `explore`，24 个 `navigate`，14 个楼梯模式。前 89 个可以确定该步普通分支的可用目标为空；直接原因仍可在检测、候选准入、建云或清理。不能给这 89 集贴上“全局排序盖过可用目标”的标签。最早形成正常候选后的反馈与排序对更早路线的影响是另两个问题。首次处在同一半径时也有 137 个成功处于 `explore`；应追踪两组后来何时第一次接纳正确实例、何时取得动作控制权。对全程未进入停车半径的另 583 个失败，首先区分真值可见、目标候选和可达性，首进圈结果不能外推。[全量动作重放与匹配口径](full_opportunity_results.md)

同场景同目标的 `bxsVRursffK:83` 和 `:20` 各有 72 次接近楼梯，前者随后在步 469 记录无前沿并 STOP，后者在步 419 转入 `navigate` 并最终成功。此例应比较分歧前的有效目标、前沿过滤集合和楼梯完成条件。另一个定向样本 `:16` 在 101、102、104 步的更新后类云非空，同时处于楼梯接近模式，因而“前帧框消失后即丢失了全部目标表示”不能解释整个窗口；候选是否属同一真值实例应另核对。[配对日志与步号](decision_findings.md) · [ep16 源码和日志对读](../system_analysis.md)

历史日志可证明的最晚一个分支应写入 L2；L3 记录候选上游事件及可能反证。将“有正确候选但被楼梯抢占”“低估绕墙路径成本”“低可信云过早删除”等升为 L4，需先核对当时可选的可达替代动作，再用保持其余条件不变的配对干预检验结局及成功组退化。模块缺陷出现频率、是否是该集主因、干预净恢复分别计数。
