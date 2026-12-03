# 第 143 步局部控制器恢复是否需要循环状态

在 `bxsVRursffK:83` 的同一决策短程复现中，原版 PointNav 第 139–143 步的五次真实调用均已保存输入、动作和后继循环张量。每一次调用分别从其现场保存的状态恢复，避免前一步 CPU 与 GPU 的数值差累积到下一次试验。两个独立 CPU 进程重载冻结权重并执行相同操作，两份派生结果（动作、隐状态散列、误差与对照）逐项相同。[恢复与比较脚本](../scripts/restore_pointnav_cpu.py)

|决策步|本次目标相对上次目标平移（m）|原 GPU 动作|完整状态 CPU|仅清零隐状态 CPU|仅清零上次动作 CPU|完整 CPU 对 GPU 后继隐状态最大绝对差|
|---:|---:|---|---|---|---|---:|
|139|0|左转|左转|左转|前进|0.004012|
|140|0.819427|左转|左转|左转|左转|0.005872|
|141|0.025|右转|右转|右转|右转|0.004580|
|142|0|右转|右转|前进|左转|0.003670|
|143|0|右转|右转|前进|左转|0.003252|

第 140 步目标变化超过部署版本的 0.1 m 重置界，原代码自行清空局部记忆，当步两个清零对照与完整 CPU 后继隐状态逐字节相同。第 143 步目标未变，入口隐状态有 2,048 个非零元素，上次动作是右转。将隐状态单独置零，或将上次动作单独置零，均改变了 CPU 网络的输出。这说明在这些现场输入上，复现目标坐标和导航深度仍不足以恢复原动作。数值操控只发生在离线局部调用，未执行替代动作，也未测量其整集后果。

## 如何核验输入与执行边界

- 新臂与上一批闭环对照的 Episode 行、起点配置块和已记录包来源一致。五次调用的入口隐状态、上次动作与上次目标均逐一匹配上一批的 SHA-256。第 143 步按实际分支指纹比较，其余四步按 begin 指纹比较。
- 第 140–143 步现场保存的归一化深度，均与上轮已校准传感器重渲染的深度逐字节一致；XY、朝向也逐个精确匹配。第 139 步不在上轮四帧深度校准范围内。现场后继隐状态的 SHA 也与这次 GPU 第 143 步未中断参考及两份恢复的 `pointnav/hidden` 后继指纹一致。
- CPU 使用部署版权重、解析出的原版 `_pointnav`、原包装器、相同深度缩放及角度计算。原方法内两处硬编码 CUDA 的张量分配改为 CPU。原动作、上次动作寄存器和上次目标在五次完整状态 CPU 推理中均匹配现场 GPU；每一步的后继隐状态与 GPU 有数值差。第 143 步最大绝对差为 0.003252，均方根差为 0.00034645。CPU 副本间的一致性与 CPU/GPU 一致性分开记录。

## 复现

服务器研究根目录下，五个原始压缩数组位于 `experiments/same_decision_restore_20261203_01/arm/pointnav_{139..143}.npz`。同目录 `decision_restores.json` 包含 GPU 参考前后及两份副本的分组件散列。原始运行时环境、模型和历史配置取自前一批的 `ep83_control`。分析器自行在两个独立 CPU 进程中重载相同权重，整个测试没有新增 Habitat 轨迹。

```bash
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
A="$R/experiments/same_decision_restore_20261203_01/arm"
C="$R/experiments/blacklist_closed_loop_20261203_01/arms/ep83_control"
O=$(mktemp -d "$R/diagnostics/pointnav_cpu_restore.XXXXXX")
/home/zyq/miniconda3/envs/vlfm/bin/python "$R/scripts/restore_pointnav_cpu.py" "$C" "$O/report.json" \
    --capsule "$A/pointnav_139.npz" --capsule "$A/pointnav_140.npz" --capsule "$A/pointnav_141.npz" \
    --capsule "$A/pointnav_142.npz" --capsule "$A/pointnav_143.npz" \
    --reference-prefix "$C/prefix.jsonl" --previous-depth-report "$R/diagnostics/blacklist_pointnav_01/pn83.json"
```

首份数值报告 `diagnostics/pointnav_cpu_restore_01/report.json` 的 SHA-256 为 `9beebe98b90a8063cf881508ca994d1bc776fb7361e2882fa6e59723ea857c1b`。每个捕获文件均有独立散列，报告含原始权重、源码、配置、历史深度报告及前缀指纹。
