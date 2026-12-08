# p53SfW6mjZe:50 卧室色前沿闭环中目标身份与停车时间窗

本次实验接续 t386 的前沿干预。t386–475 执行该次干预动作，t476 恢复原策略。t489 原策略复核成功、建立了合法马桶 #202 的对象点云并接管导航。最终 500 步耗尽，SR、SPL 均为 0。单独穷举表明，首次确认时已经没有足够的动作让机器人合法停车。

## 决策与真值复核

| 决策前时间步 | 决策前可见的 #202 真值像素 | 实际使用的证据和动作 |
|---|---:|---|
| 476–480 | 0 | 原策略恢复探索。|
| 481、482 | 45、109 | 这两帧继续 explore，执行前进、左转。原日志在第 3678、3681 行记录动作，未保留低分检测原始返回。|
| 483–488 | 0 | 继续探索。|
| 489 | 2238 | YOLO 同帧复测 0.901855，箱约为 (542,281)–(592,340)。SAM 轮廓通过偏移检查。实际 Qwen9B 回答 yes，对象点云更新，立即进入 navigate 并前进。参见 worker.log 第 3700–3707 行。|
| 490、496–499 | 2238、2238、1434、1560、1560 | 均有合法马桶像素，原日志均记录检测更新，同帧复测 YOLO 为 0.901、0.901、0.858、0.881、0.881。其余 491–495 帧为 0 像素。全段只发生一次 Qwen 复核。|

t489 的 SAM 二值掩模共 1535 像素，其中 1526 像素落在实例 #202 上。掩模精确率 99.41%，同真值掩模的交并比为 0.6791。完整回放的 t489 RGB 和归一化深度哈希均与策略当步输入一致。本次策略实际选择的平面目标为 (−4.4784643564, 12.5098479664) 米，像素级溯源唯一匹配 t489 的 (u=545, v=297)，深度 3.460824 米、实例 #202、投影平面误差为 0。合法目标有 #202、#260、#714。

t489–499 的 11 个动作保持同一目标点。到点平面距离由 4.0001 米减到 3.8384 米。5 次前进中有 4 次位移不足 1 厘米。开始接近时距最近合法视点的测地距离为 2.9336 米，终局为 2.7739 米。两种距离分别对应策略点和评估视点。500 个实际外部动作中 STOP 数为 0。进展不足是这一段轨迹的现象，以下实验检验了从首确认时刻仅改善近距控制是否有可能挽救本例。

## 固定实际动作前缀的合法 STOP 检验

对时刻 t，在原始历史 episode 初始化后执行本次闭环分支的前 t 个实际动作，再允许“前进、左转、右转”任意组合并预留一次 STOP。相机俯仰可以省去，因其不改变机体位置或朝向。任一合法目标视点的 Habitat 测地距离小于 0.10 米即允许成功。渲染、GPU 和模型服务均未使用。

| 分支时刻 | STOP 前最多可执行的移动或转动次数 | 起始合法视点测地距离 | 检查的状态（含重复） | 结果 |
|---|---:|---:|---:|---|
| 478 | 21 | 4.2601 米 | 6,943 | 在下述保守平移界内，无成功路线 |
| 481 | 18 | 4.2408 米 | 574 | 同上 |
| 482 | 17 | 4.0124 米 | 328 | 同上 |
| 489 | 10 | 2.9336 米 | 88,573 | 无剪枝穷举全部动作串，最近只到 1.3460 米 |

t489 逐个检查长度 0 到 10 的全部动作串，在每个节点用全体合法视点计算立即 STOP 是否成功，最短距离为 1.345991 米。实际可执行的最佳见证是“右、进、左、进、右、进、进、进、进、进”。即使直接给出目标实例和路网，确认后也无法在预算内挽救该分支。对 t478、481、482 使用更宽松的水平直线距离下界。在全部合法视点及其路网投影上取二维最近距离，超出 0.10 米半径加剩余动作数乘以 0.26 米、另加 0.002 米容差时才停止扩展。原配置每次前进 0.25 米，搜索中最大实测水平位移为 0.250001 米。搜索未达资源上限，未做坐标量化和朝向合并。这三项结论依赖动作平移界，证据强度区别于 t489 的无剪枝结果。单例不支持以放宽置信阈值作为普遍改进。

## 证据与复现

服务器研究根目录为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research`。

- 策略动作、实际 Qwen 输出与评估汇总位于 `experiments/room_routes_20261208.xW5vn3/policy_forks_continued/ep50_bedroom/{fork.jsonl,worker.log,final_result.txt}`。动作 JSONL 的 SHA-256 为 `8081e927fc8964d634e038dfd86fa3fb554fc91391ff6803f5aea78f7f4ae21d`，日志为 `93fd44832b89fc31faf5f95ef3bda96adf6ae4b505eaa3c3a678f3c713a75c6b`。
- 各步合法实例像素、RGB 哈希和测地距离位于 `experiments/room_routes_20261208.xW5vn3/camera_audit/policy_forks_continued_ep50_bedroom.json`。t386–499 共 114 帧的 RGB 全部与策略输入逐字节相同。
- 掩模、像素溯源与独立标注图位于 `experiments/room_lineage_50_01/{lineage.json,489.jpg}`。脚本为 `experiments/room_lineage_code_20e3550/trace_actual_handoffs.py`。输出区分实际 Qwen 回复和复测检测分数。
- 原生动作穷举输出位于 `experiments/room_lineage_50_budget_01/standing_stop_budget_{478,481,482,489}.json`。脚本版本为 `31abe66`，调用格式如下，输出目录须为新目录。

```bash
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
E="$R/experiments"
out=$(mktemp -d "$E/room_budget_repeat.XXXXXX")
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet \
  PYTHONPATH=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg \
  /home/zyq/miniconda3/envs/vlfm/bin/python "$E/room_budget_code_31abe66/actual_budget_search.py" \
  "$R" "$E/room_routes_20261208.xW5vn3/policy_forks_continued/ep50_bedroom" \
  "$E/room_lineage_50_01/lineage.json" "$out"
```
