# 全量历史停车机会审查口径

2026-12-03。在已确认的 2000 个 HM3Dv1 Episode 上按原始动作回放。完整队列包含 710 个失败、1290 个成功，覆盖 20 个场景。所有 Episode 在读取本轮回放结果前入组。用户批准单进程 CPU、2 GiB 内存、1–2 小时、1 GiB 磁盘，使用已有场景与模型资产，关闭渲染、传感器及模型推理。

## 要回答的问题

1. 在原策略可以选择动作的时刻，有多少 Episode 到过协议允许 STOP 的位置？有多少失败曾到达、离开，最终没有成功？
2. 首次进圈后，原成功通常在第几次符合距离条件的决策中停止？若中间离开过，这与首次进圈至实际停止的总动作数有多大区别？
3. 到达机会和利用机会在不同场景、目标类别、运行版本中怎样分布？这些描述可以定位后续语义和策略状态审查的样本。

## 计数单位

决策步从 0 开始。以 `d_t` 表示执行该步动作**之前**，按历史 Habitat-Lab 位置变化缓存计算的、智能体到该 Episode 全部合法目标视点的最短测地距离。读取实际分片的成功半径 `r`；定义 `I_t = 1[d_t < r]`，等于边界时计圈外。目标中心距离、机器人与策略目标的平面距离另有定义。

- **曾有机会**表示至少一个动作前 `I_t=1`。最后动作执行后的位姿单独保存；没有下一次决策时，进入该位姿不会增加一次可停车机会。
- **机会次数**为所有 `I_t` 之和。一次**连续区间**是由相邻的圈内决策组成的极大区间，首末索引均包含。**再次进入**需要中间至少有一个圈外决策。
- **离开**指有圈内决策，随后出现圈外决策。仅末动作从圈内移到圈外另记边界情况。按最后决策位置区分失败者“机会已过去”和“结束时仍可停”；曾经离开又回来的一集可能仍属于后者。
- **停止序次**以一集为单位，是原始成功执行 STOP 时的累计圈内决策数，包括发出 STOP 的当次。另计首次进圈到实际 STOP 相隔多少个策略步，出现长时间出圈时两者会相差很大。环境执行的 STOP 以动作 0 为准，策略内部的 `stop_called` 保留原义。

## 核验与归因边界

从原主索引联结 UID、场景、数据集行、起始位姿、分片配置和 stdout 决策序列。固定历史 Habitat-Sim 0.2.5、智能体几何、原生控制、有效导航网格和合法视点。先以此前 12 集校准组并入历史 15 集末段样本，去重得到 25 集；逐项比较已知的末动作前后距离、终局窗口、动作哈希和楼梯高度判据。全量后再与独立场景 28 集及楼梯信号 28 集交叉核对。初始数据集元数据与历史运行时合法视点测地距离分别保留。

单集须通过输入身份、日志连续性、端点与协议核验后才进入行为统计。任何未知距离或不一致单独报告，并在各自的分母中标明。离线的“当时允许停”只用来定位机会。目标有没有出现在相机里、策略当时辨认出了什么、改变规则能恢复几集，分别需要图像配准、内部记录和闭环干预。

## 校准时发现的调用顺序差异

25 集先导样本中，DYehNKdT76V:87 第 20 步揭示了一个连续距离差异。在相同的原始动作和当前位置上，每个位置单独新建寻路请求得到 9.00525 m；旧几何探针对原生位置发起查询并按坐标记忆，得到 9.18471 m；按历史安装的 Habitat-Lab 代码更新距离，得到 9.10468 m。该步当前坐标与最近刷新坐标完全一致。连续距离取决于多目标寻路请求的复用及调用顺序。

正式版本按历史先后次序执行原生动作，每集复用同一 MultiGoalShortestPath，只有相对上次刷新位置超出 Habitat-Lab 的 allclose 容差才调用 find_path。随后记录请求对象给出的距离。对这集 303 个状态逐步执行历史安装文件中 DistanceToGoal.update_metric 与 HabitatSim.geodesic_distance 的方法体，正式实现与其最大差异为 0；四种比较方法均对 302 次决策给出相同的停车资格。其余先导核验包括之前 15 个末段的身份与长度，以及从基座路长复算的原始 SPL、SoftSPL。所有量均另存校验文件，旧数值差异仍可查。

## 服务器复核入口

正式模拟工作树固定于 64b0d3a。数值距离以每集 N+1 格式落盘，最后一个值属于末动作执行后的状态。进程以单个核运行，OpenMP／BLAS 线程数均为 1，CUDA 设备不可见。该任务重放确定的原动作序列，未抽取随机动作。运行器创建新输出目录，研究根目录中的运行参数、环境、进程与资源记录保存在 `diagnostics/full_opportunities_01_runtime/`。

在服务器独立研究根目录可用下列命令复核，重复运行须指定新的输出位置。

```bash
P=/home/zyq/miniconda3/envs/vlfm/bin/python
H=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg
I=data/episode_master_index.csv
R=diagnostics/full_opportunities_01
A=diagnostics/full_opportunity_summary_01
F=diagnostics/full_opportunity_calibration_02/refresh_source_check.json
CUDA_VISIBLE_DEVICES= PYTHONPATH="$H" "$P" worktrees/stop_geometry_64b0d3a/beliefmapnav_failure_research/scripts/replay_full_opportunities.py "$I" "$R"
"$P" scripts/verify_full_opportunities.py "$I" "$R/episodes.jsonl" "$R/independent_checks.json" --historical-trace "$F"
"$P" scripts/summarize_full_opportunities.py "$I" "$R/episodes.jsonl" "$A" --observations diagnostics/screen_02/endpoint_observations.csv --terminal-windows diagnostics/last_opportunity_01/windows.csv --tail-validation diagnostics/native_stop_tail_02/tail.jsonl
"$P" scripts/summarize_opportunity_context.py "$I" "$R/episodes.jsonl" "$A/context.json"
"$P" scripts/match_opportunity_entry_modes.py "$I" "$R/episodes.jsonl" "$A/matched_entry_modes.json" --pairs-csv "$A/matched_entry_pairs.csv"
"$P" scripts/plot_full_opportunities.py "$A/summary.json" "$A/stop_opportunities.png"
```
