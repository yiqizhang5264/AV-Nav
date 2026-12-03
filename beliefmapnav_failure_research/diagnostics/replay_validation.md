# 用历史动作恢复哪些证据

2026-12-03。研究对象是原始固定策略已经执行的动作。以下结果回答机器人当时在何处、相机面向什么，以及同一决策步打印了什么。闭环策略在另一个动作选择下会取得什么结果，仍待干预实验。所有步号从 0 开始，画面和距离均对应执行该步动作之前，另行标注的末态除外。

## 重放几何的校准

从主索引按场景、Episode 和原日志区间取出起点、四元数及完整动作序列。12 个配对校准 Episode 各有两项历史距离参照。末步后距离来自评估记录；末步前距离等于末步后距离加该步 distance_to_goal_reward。距离目标为数据集列出的合法视点集合，另按世界坐标 y 的极差是否超过 0.9 m 核对 traveled_stairs。

| 方法 | 满足末步前后误差门限 0.01 m 及楼梯判据 | 核验结果 |
|---|---:|---|
| 归档 basis.navmesh、手动更新朝向和平移 | 1/12 | 如 ep83 估计终点约 0.443 m，原记录为 5.783 m。此方法的中间位姿弃用。 |
| 历史场景配置、智能体尺寸、原生 Habitat-Sim 动作和导航网格设置 | 12/12 | 24 个距离之差全部为 0，12 个楼梯布尔量一致。各集每个策略步均取得有限的合法视点距离。 |

两种方法同时改变了网格配置和动作执行方式，现有比较不能独立分配二者对误差的贡献。12 集端点校验在 CPU、零传感器和关闭渲染条件下运行。指定的 vlfm Python 通过进程级 PYTHONPATH 导入历史 0.2.5 Habitat-Sim。查询每集的有效场景配置、智能体半径、网格参数、动作哈希、软件路径和结果，可读服务器 `diagnostics/native_motion_01/geometry.jsonl` 和 `summary.json`。失败的归档网格对照保存在 `diagnostics/action_geometry_01/`。

排除这 12 集涉及的全部 5 个场景后，另以种子 20261203 在其余 15 个场景按场景各抽 1 个可匹配的失败，再选同场景、同类别、同运行 attempt 且起始测地距离最接近的成功。先冻结名单，再读取动作和端点。共 14 对、28 集；QaLdnwvtxbs 的 99 个 Episode 全部成功，缺少匹配的失败。14 对的起始距离差中位数 0.276 m，2 对超过 1 m，最大 10.144 m。28 集的末动作前后距离误差全部为 0，楼梯判据均一致，单进程零渲染用时 30.11 秒。该测试仅检验动作重放的端点复现性；配对差异应保留在未来因果比较中。名单及结果分别在 `diagnostics/independent_motion_sample_01/` 和 `diagnostics/independent_motion_01/`。

## 对齐到历史相机和合法实例

额外配置与原 RGB 同位姿、同内参的语义相机，按原动作在相机局部坐标系执行俯仰。只在选择的步渲染 640×480 RGB 和实例 ID。先用每集数据集的合法目标清单、场景 semantic.txt 的 ID 与原类别、引擎中的 semantic_id、对象 ID 和类别相互核对。例如 wco 场景中 folding chair 921 属于该集合法 chair，qy 场景中 tv 8 属于合法 tv_monitor。

同一步的原图相机面板与重放 RGB 在 320×240 尺寸比较。略去标题，按固定规则屏蔽原图高饱和颜色及其邻域，保留标题以下至少 75% 的区域。有效区域内通道平均绝对误差须 ≤5，逐像素通道均值误差的第 95 百分位须 ≤15，强度范围为 0–255。同窗另五个采样步中，最佳错配的误差须比同序图像高至少 2；历史或重放画面近重复时保留未知。比较覆盖所抽的五个错步；两个未抽样的相邻动作仍可能产生相同画面。引擎标注、RGB 配准、末端几何或实例映射任一缺失时，历史帧实例栏保持空值。零像素指通过全部门槛的该帧未投影到相应合法实例。

| 预先固定或追加的窗口 | 数量 | 采样帧次 | 可用于实例判断 | 保留未知 |
|---|---:|---:|---:|---:|
| 首批同信号成败对照与 chair、tv_monitor 两个终局 | 4 | 24 | 16 | 8 |
| 用户提出的 ep16 与匹配的 ep84 | 2 | 12 | 12 | 0 |
| 据原日志追加的 ep16 连续窗口及 ep83、ep20 楼梯退出窗口 | 3 | 18 | 15 | 3 |

共 6 个不同 Episode、54 帧次、52 个不同的 Episode–步组合。43 帧次通过，11 帧次因重复或无法区分步号保留未知。两次独立渲染均覆盖 ep16 的步 101、103，合法实例像素逐项一致。去重后有 41 个可用步、11 个未知步。四次渲染进程的墙钟时间依次为 7.31、20.29、11.57、16.41 秒，共 55.58 秒，其中包括场景加载和图像比较。每次启动前均核对物理 GPU 3 为 16 MiB、0% 利用率、无计算进程。本轮无感知模型调用。

逐帧审查的位置为服务器 `diagnostics/semantic_review_join_01/frames.csv`。每行含原图路径和哈希、决策步、动作、日志行号、匿名外观判读（若有）、配准误差、拒绝原因、实例 ID 和像素数。重复项保留各自的批次及门判定。各窗口原始配准分数、相机参数、观测位姿和末步检查在对应的 `windows.jsonl` 中。上一轮对外观和叠加的盲评详见[决策窗口审查](decision_findings.md)。

## ep16 的连续观察与楼梯分支

| ep16 决策步 | toilet 446 像素 | 到最近合法视点的重放距离（m） | 原始决策模式 | 本周期打印目标地图非空 |
|---:|---:|---:|---|---|
| 99 | 2895 | 1.734 | explore | 无此打印 |
| 100 | 4747 | 1.485 | get_close_to_stair | 无此打印 |
| 101 | 7094 | 1.238 | get_close_to_stair | True |
| 102 | 8169 | 0.991 | get_close_to_stair | True |
| 103 | 8797 | 0.747 | get_close_to_stair | 无此打印 |
| 104 | 7243 | 0.509 | get_close_to_stair | True |

这六步选的都是前进。步 103 的匿名判读为外观清楚、无叠加，配准后仍有 8797 个合法目标像素。步 106 已无该目标的标注像素，仍处于接近楼梯模式，当时距离为 0.291 m。ep16 此后失败，终距 3.9045 m。在步 99–104，系统实际逐步接近合法视点，并有三次非空地图打印。现有证据不足以判定被保存点云是否对应实例 446、何时清除，以及前进动作是否由该目标证据驱动。ep84 对照窗的六步均无合法目标像素；与 ep16 的初始高度相差 3.000 m，且两例都来自同一场景。

## 同信号的成功与失败

| 轨迹 | 首个入选的地图与楼梯重合步 | 楼梯接近序列结束时 |
|---|---|---|
| bxsVRursffK:83，失败 | 步 397 可见合法实例 219，占画面 14.19%（43600 像素），距最近合法视点 0.0668 m，同周期地图非空。 | 步 464–469 的六个配准帧均无合法目标像素。步 469 的距离为 5.783 m，日志行 405415 打印当前探索无前沿，行 405416 选 STOP。 |
| bxsVRursffK:20，成功 | 步 345 可见合法实例 27，占画面 6.72%（20647 像素），距最近合法视点 0.0666 m，同周期地图非空。 | 步 416–418 画面无法分辨具体步号。步 419–421 三帧均无合法目标像素，均选择 navigate，当时距最近合法视点 3.9993 m，策略打印内部目标 XY 距离 4.0658 m。此后成功。 |

从上表两个锚点向后各累计 72 个接近楼梯动作。两集开始该序列时都具备协议停车距离和当前帧合法目标像素。区别出现在楼梯流程之后，成功例在所核的三个切换后画面中继续按内部目标导航，失败例到达无前沿停止分支。无法据此确认成功例的内部目标点始终属于实例 27，也无法判断失败例候选为何丢失或被禁用。

为检查这对案例的代表性，从全体 2000 集取出有同周期打印的全部 28 集。逐集重新查找第一次正打印及其后紧邻的动作，检查原日志行号、总共现次数和是否夹有反向打印，再重放至该动作。28 集的末步前后误差均为零，楼梯判据全部一致。表中每集只计第一次共现，不使用这一集后续的最小距离。

| 原结果 | 有同周期打印 / 组总数 | 首次共现距合法视点 <0.1 m | ≤1 m | 距离中位数（范围），m |
|---|---:|---:|---:|---:|
| 失败 | 21/710 | 1/21 | 2/21 | 3.773（0.067–16.939） |
| 成功 | 7/1290 | 1/7 | 2/7 | 2.168（0.067–2.642） |

在 28 个首次共现点中，恰好只有被详查的 ep83 和 ep20 处在协议停车半径内。把这对案例的“当时可停”推广到其余 26 集会产生错误归因。远处的打印可能来自合法但更远的目标，也可能来自关联或跨层错误；识别这两种情况还需当时的候选点云归属。原日志筛查、定位、距离与统计分别在 `diagnostics/screen_02/endpoint_observations.csv`、`diagnostics/all_stair_exposures_01/pilot.csv`、`diagnostics/stair_geometry_01/geometry.jsonl` 和 `by_outcome.json`。

源码上，`BaseObjectNavPolicy.act` 先取候选目标，再处理未结束的楼梯流程；`_get_close_to_stair` 在部分条件下委托 `_explore`。ep83 的精确停止文案来自当前楼层前沿为空或零哨兵、相关楼梯及紧搜索条件已求值的分支。需要补记候选禁用前后的 goal、楼梯状态、前沿过滤前后集合、委托分支及目标点云身份，才能区分备选解释。[动作仲裁](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/base_objectnav_policy.py#L253-L456) · [无前沿分支](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/itm_policy.py#L243-L269)

## 终局停车机会的三个证据层次

全量 2000 集均纳入末步审查。710 集失败中，15 集末次动作前位于协议半径内，14 集在动作后仍在半径内。原日志中可用末态距离与距离增量证明这 15 次末步机会。仅允许通过不移动基座的相机俯仰向前回溯时，15 集的严格日志下界均为一次。含转向的候选窗可延伸到 2–10 次，但原生转向会调用位置过滤，必须核验基座位置。见 `diagnostics/stop_tail_02/`。

对上述 15 集逐一重放原动作，依历史 Habitat-Lab 的位置缓存规则更新距离，从末次决策逆查至第一个圈外状态。15 集末动作前后误差均为零，楼梯判据一致，所有窗口均找到起点。**重建出的连续圈内决策为 2–55 次，中位数 14 次。** 15 集均至少 2 次，14 集至少 3 次。最长为 mv2HUxq3B53:8 的步 445–499；wcojb4TFT35:13 为 486–499，共 14 次；qyAac8rV8Zk:0 为 494–499，共 6 次。窗口中允许出现前进；执行前进后仍可能留在协议半径内。逐步轨迹、查询缓存索引、原日志动作和窗口前一圈外步见 `diagnostics/native_stop_tail_02/tail.jsonl`。依据恢复的中间距离需标记为重放证据。

chair 失败例在步 495 和 498 的合法折叠椅 921 分别占 15055 和 12959 像素，两帧盲评均为不确定且无叠加；其他四个采样步因近重复保留未知。tv_monitor 失败例步 494 有电视 8 的 5690 个像素（1.85%），两轮判读均为不确定，步 495–499 的五帧可配准且均无电视标注像素；末次前进将距离从 0.05061 m 增至 0.13477 m。合法视点距离、单帧语义投影、外观可辨性和在线停止依据须分别记录。

15 集占全部失败的 2.11%、全队列的 0.75%。该比例只描述末决策前的已观测条件，未计入更早进圈又离开的其他 Episode。覆盖 15 集的事后特权规则即使全部恢复且原成功无退化，也只对应全队列 0.75 个百分点；实际闭环恢复和退化均未测量。

## 复核步骤

在服务器独立研究根目录执行，复跑时使用新的输出目录。几何脚本关闭渲染。渲染脚本需先确认所选设备空闲，设置检查过的物理设备 UUID，再指定逻辑设备 0。每个 summary.json 保存输入 SHA-256、软件版本和脚本哈希。

```bash
P=/home/zyq/miniconda3/envs/vlfm/bin/python
export PYTHONPATH=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg
I=data/episode_master_index.csv
S=diagnostics/decision_pilot_01/pilot.csv
CUDA_VISIBLE_DEVICES= $P scripts/probe_habitat_motion.py "$I" "$S" diagnostics/native_motion_01
$P scripts/independent_motion_sample.py "$I" "$S" diagnostics/independent_motion_sample_01 --seed 20261203
CUDA_VISIBLE_DEVICES= $P scripts/probe_habitat_motion.py "$I" diagnostics/independent_motion_sample_01/pilot.csv diagnostics/independent_motion_01
$P scripts/select_stair_exposures.py "$I" diagnostics/screen_02/endpoint_observations.csv diagnostics/all_stair_exposures_01
CUDA_VISIBLE_DEVICES= $P scripts/probe_habitat_motion.py "$I" diagnostics/all_stair_exposures_01/pilot.csv diagnostics/stair_geometry_01
$P scripts/summarize_stair_exposures.py diagnostics/all_stair_exposures_01/pilot.csv diagnostics/stair_geometry_01/geometry.jsonl diagnostics/stair_geometry_01/by_outcome.json --success-radius-m 0.1
CUDA_VISIBLE_DEVICES= $P scripts/validate_tail_geometry.py "$I" diagnostics/stop_tail_01/tail.csv diagnostics/native_stop_tail_02
$P scripts/select_followup_windows.py "$S" diagnostics/decision_followup_01 --window bxsVRursffK:16 99 101 104 --window bxsVRursffK:83 464 469 469 --window bxsVRursffK:20 416 419 421
$P scripts/probe_semantic_windows.py "$I" "$S" diagnostics/semantic_smoke_01 --uid bxsVRursffK:83 --gpu-device 0
$P scripts/probe_semantic_windows.py "$I" "$S" diagnostics/semantic_windows_01 --uid bxsVRursffK:20 --uid wcojb4TFT35:13 --uid qyAac8rV8Zk:0 --gpu-device 0
$P scripts/probe_semantic_windows.py "$I" "$S" diagnostics/semantic_anchor_01 --uid bxsVRursffK:16 --uid bxsVRursffK:84 --gpu-device 0
$P scripts/probe_semantic_windows.py "$I" diagnostics/decision_followup_01/pilot.csv diagnostics/semantic_followup_01 --uid bxsVRursffK:16 --uid bxsVRursffK:83 --uid bxsVRursffK:20 --gpu-device 0
$P scripts/summarize_semantic_review.py "$I" "$S" diagnostics/decision_link_01/frame_evidence.csv diagnostics/semantic_review_join_01 diagnostics/semantic_smoke_01 diagnostics/semantic_windows_01 diagnostics/semantic_anchor_01 diagnostics/semantic_followup_01
```
