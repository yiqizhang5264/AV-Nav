# 第 91 集真实策略接管后的目标身份与路径执行

本次对象是 `p53SfW6mjZe:91` 的卧室前沿承诺臂。t317–409 承诺走向备选前沿，t410 恢复 BeliefMapNav 的原决策。该臂真实运行到 t499 后耗尽预算。它与较早的真值网格导航到卧室、抵达后执行固定环视的机械实验有不同的起始观测、行动和终局。

## 从实跑 RGB 到入库目标

按 `fork.jsonl` 的实际动作列逐步重放。相机审查对决策根后的 183 帧均通过原始 RGB 字节校验。九个检测更新步的原生深度经 Habitat 归一化，与实际存储的 PointNav 深度哈希也一致。对这些步使用相同 YOLOv7、MobileSAM 及 JPEG 传输再测。Qwen 结果直接读取实际策略的 `worker.log`。

|实际策略步|合法实例 #202 像素数|候选与决策|
|---|---:|---|
|380|1|首次出现合法像素。当时还在承诺走向前沿|
|413|2,471|YOLO 0.906。SAM 掩膜的 1,963 像素中 1,521 个属于 #202。原日志仅此步有一次 Qwen 复核，返回 yes。掩膜触发 `too_offset`，该步继续 explore|
|414|2,602|YOLO 0.902，SAM 的 1,818/1,829 像素属于 #202，仍触发偏边规则，继续 explore|
|415|1,410|YOLO 0.874，SAM 的 1,352/1,373 像素属于 #202，掩膜 IoU 0.945。偏边门限通过，日志首次确认已有目标，进入 navigate|
|416、417、423|各 2,602|检测重复出现，掩膜均触发偏边门限；已选导航点仍保留|
|424、425、426|1,410、1,846、1,999|日志再次报告类点云存在，重测掩膜 IoU 依次为 0.944、0.952、0.914，导航点保持|
|427–499|0|随后没有再次看见合法马桶，策略持续持有同一导航点|

检测更新步和 Qwen 请求是两种日志事件。`worker.log` 的 “update the object map” 在实际偏边检查之前打印。t413 的 Qwen 接受也发生在偏边检查前。源码为部署 `vlfm/policy/base_objectnav_policy.py` 第 746–790 行。用服务器 `rg -n` 定位，实际复核回答在日志 L2394，t413、414、415 的动作在 L2398、2400、2405。

点的身份可以直接校验。t415–499 共 85 步，策略所选 XY 始终为 (−6.524020322353533, 8.436526116259493)。在该点首次出现之前和当步的合格掩膜中，按部署的腐蚀、深度过滤、相机外参和投影重建来源点，逐轴匹配容差 0.0002 m。唯一匹配是 t415 的像素 (357,288)，其 XY 残差为 0，高度 0.3765 m、原始传感器深度 4.0721 m。任务目标集、语义实例表及运行时语义图均指向合法的 `toilet_202`。这能排除本次接管由错误对象点引起。

## 同一真实接管状态的执行反事实

三条路径共享从 episode 开始至 t415 决策之前的全部实际动作。此时距对象导航点 4.091 m，最近合法停车视点的测地距离为 3.026 m。第二、三条路径均在 85 个剩余动作内通过原生控制执行，没有位姿跳转。

|t415 后的执行器与停止规则|动作数（含前缀）|最终合法视点距离|成功|SPL|
|---|---:|---:|---:|---:|
|真实运行中的 PointNav 及原策略|500|9.4698 m|0|0|
|同一感知点，真值 navmesh 引导至点附近，1 m 内保留部署前进与停车规则|439|0.0765 m|1|0.10424|
|直接以合法视点真值指导离散动作及停车|432|0.0367 m|1|0.10499|

原轨迹从 t415 起走了 12.910 m，56 次前进中有 4 次位移不足 1 cm。同期距实际物体导航点的最小平面距离为 3.413 m，全程没有触达 2 m 撤销计数范围或 1 m 近距停止范围。距评估合法视点最近为 2.949 m，末距 9.470 m。最终真实评估记录为 `timeout_true_positive`、`target_detected=1`、`stop_called=0`。

保持原感知点时，仅为实现网格跟随将物体点的同高投影吸附到最近可走网格，移动 0.218 m，规划出的接近路线为 3.958 m。进入 1 m 后按原对象前进与停车条件执行，t438 距物体点 0.577 m，自主触发原 STOP。此分支规划输入包含特权网格，不读取合法停车视点。终局成功按原 0.10 m 合法视点协议离线核验。它表明本例已经拿到能支持停车的正确点，剩余预算也充足；在该具体状态下，更换局部路径执行足以恢复失败。它没有识别 PointNav 选错路线的唯一内部原因，也不能代表仅改房间优先级的一般收益。

## 可复验证据

服务器研究根目录为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research`。真实运行位于 `experiments/room_routes_20261208.xW5vn3/policy_forks_continued/ep91_bedroom/`，含 `fork.jsonl`、`worker.log`、`final_result.txt`。同次运行的独立相机证据位于 `experiments/room_routes_20261208.xW5vn3/camera_audit/policy_forks_continued_ep91_bedroom.json`。追加审查保存在 `experiments/room_lineage_91_01/lineage.json`、`approach.json`、`413.jpg`、`415.jpg`。

以下命令在服务器 `experiments` 目录执行，结果目录及结果文件使用新名。第一个程序还原现场观测并核对模型链，第二个程序仅用 CPU 调用 Habitat 原生动作。

```bash
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
P=/home/zyq/miniconda3/envs/vlfm/bin/python
A=$R/experiments/room_routes_20261208.xW5vn3/policy_forks_continued/ep91_bedroom
cd "$R/experiments"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
CUDA_VISIBLE_DEVICES=0 "$P" room_lineage_code_20e3550/trace_actual_handoffs.py "$R" "$A" room_lineage_repeat
CUDA_VISIBLE_DEVICES='' PYTHONPATH=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg "$P" room_approach_code_271cc72/approach_actual_aim.py "$R" "$A" room_lineage_repeat/lineage.json room_lineage_repeat/approach.json
```

`lineage.json` 的 SHA-256 为 `99013b4512d64f3888196c1f13a9d9c39a8d17af5529eb83ebb689de671a9c8d`，`approach.json` 为 `c37d91f3f3954e4dca72833bbdc0b6f63ff00c0f499229636b3ad107b079334a`。[点云来源审查](trace_actual_handoffs.py) · [真实接管点的两种执行对照](approach_actual_aim.py)
