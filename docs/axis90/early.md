# 已确认目标时提前结束复看

2026-12-20 · HM3Dv1 · p53SfW6mjZe:42 · 控制器和实验提交 4cb2c5ee2d9b04da4c1c32b0dc85e31a31cf1237

## 在线规则

[当前控制器](../../scripts/ch4_evidence.py) 通过 ch4_evidence:install 启用。在实到机身检查、取景、截断与可见性检查合格后，先对当前轮按规划顺序依次拍到的所有指定照片进行复核，再决定是否继续复看或采纳新的朝向规划。原计划身份和站数始终保留。

|时机|允许使用的证据|动作|
|---|---|---|
|两站或三站的第一站完成|触发时冻结的几何与本站双向投影，边缘误匹配检验通过后仅发送本站一张 RGB|无冲突、目标特征明确、肯定结论才能提前接近|
|三站的前两站完成|按顺序复验两站实测表面和双向空间关联，提交这两张指定 RGB|联合复核确认才提前接近|
|原计划最后一站|沿用原有完整复核|按最终结论执行|
|站点不可达、实拍截断或拍摄失败|没有合格的新照片|不触发提前复核。每站最多两次替代，不能把失败行程降级成短计划|

[评估与接近](../../scripts/ch4_assoc_policy.py) 分开执行。中途空间证据不足、模型答复不完整、否定或不确定均无权接近。中途否定也不写入最终负面记忆。此时保留已有照片和正常重规划逻辑。通过后记录 early_confirmed，清空剩余复看队列、试算缓存及旧路点，立即按当步实测状态调用原有 dock。原生已有对象云不能单独授权这一转换。停靠机身、可见度、朝向和两套点云检查仍然生效。若接近失败，原有安全退出和原生接管逻辑不变。完整三站最坏每轮可能发出单图、双图和三图共三次语义请求，应单独统计推理成本。

## t269 条件分支

旧轨迹 Z/run04 从 t258 开启一次复看。原站序 C → B。t269 的 C 合格，原控制器随后采纳朝向变化，重开第二轮 C → B → A。新分支读取旧事件时截断至 t269 的实拍事件。校验原动作及 RGB、深度、GPS 和罗盘，并在 Habitat-Lab 中重建现场。复用之前本机 Qwen3.5-9B 对同一完整请求的真实回答，核对请求和唯一图片的 SHA-256。本次没有重新调用 Qwen，既未提供之后的照片，也未向策略提供语义真值。

|动作前 t|实测|实际执行|
|---|---|---|
|269|C 站，触发帧与本站双向一致率 97.60% 和 93.57%。Qwen 判为沙发、target_parts、无冲突。历史云和共享云最近距离 0.8752 和 0.9475 m，均不满足停靠距离|取消 B 和后续复看。动作 4 将俯仰从 −30° 恢复至水平|
|270|当前航向与路段一致，PointNav 建议左转，原终端路段控制选择前进|动作 1，前进 0.25 m，未碰撞|
|271|历史云最近距离 0.6357 m，共享云 0.6999 m，朝向误差 4.04°，两组现场检查都通过|动作 0，STOP。Habitat 到合法停靠视点集合的距离为 0.04269 m|

|同一前 269 个动作|动作数含 STOP|路径长度 m|成功|SPL|
|---|---:|---:|---:|---:|
|旧轨迹，最终由原生策略 STOP|313|30.3040|1|0.232448|
|从 C 站切入提前接近|272|26.3040|1|0.267796|

只比较这条条件分支，两者均成功，相差 41 个动作和 4.00 m。新分支 t271 的 STOP 照片与旧 t271 的 C 站照片不是同一帧。独立语义回放逐像素核对终点 RGB，沙发 561 可见 61,933 像素。共享点云在终点获深度支持的 3,977 个不同像素中，3,939 个属于该沙发，37 个属于抱枕，1 个未标注。

**适用范围**　使用的是开发案例的旧触发，当前连续预算规则原本会拦截这次 t258 激活，且旧轨迹 t269 已有原生对象云。PointNav 从重置状态接入，未恢复完整上游策略隐状态。该实验验证已有确认如何转为真实接近和安全 STOP，不能用于估计从出生点运行时的触发频率、成功率或净收益。下一步开发集评估单列自然触发数、首次确认所在站次、确认后停靠成功率、误确认、模型调用数和耗时。

## 复现及证据

T 为 /home/zyq/AV-Nav/runs/ch4_early_review_20261220a。Z、G、J、R 及原轨迹数据散列见[单图复核](single.md)。T/fork01/run.json 保存命令、提交、Python 及设备，settings.json 保存权重和模块散列、推理种子 0 及 PointNav 模式，task.json 保存任务种子 100 和配置 SHA-256。Habitat Sim 0.2.5，RTX 6000 Ada GPU 2，torch 2.6.0+cu124。原始输入为 J/chat03/call_001.json，完整请求 SHA-256 为 2f655ce59c2d0ae131163f66b06ab778b71f5cccb854d4a6ac115781cfc156bd。T/fork01/active/events.jsonl 记录授权与控制，motion.jsonl 和 result.json 记录实际执行结果。Z/replay_run04/golden.json 是历史比较轨迹。T/terminal.json 来自事后独立检查。

使用新输出目录 OUT，根目录为对应提交的服务端独立工作树。先运行[分支测试](../../scripts/ch4_early_branch.py)，再单独验证终点。原始数据保留不变。

```bash
export CH4_FRAMING=stable_route CUDA_VISIBLE_DEVICES=2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
P=/home/zyq/miniconda3/envs/vlfm/bin/python
"$P" -Bu scripts/ch4_early_branch.py "$R" "$Z/run04" "$G/replay04" "$J/chat03/call_001.json" "$OUT/fork01" --t 269
"$P" -Bu scripts/ch4_first_eval.py "$R" "$Z/run04" "$T/audit_plan.json" "$OUT/poses01" --save-instances
```

audit_plan.json 包含触发步和该分支从触发至 STOP 之前的动作列表。以 ch4_assoc_terminal.audit_surfaces 核对终点。主测试 python -m unittest discover -s tests -v 共 242 项，本机通过 241 项，跳过 1 项 OpenCV 测试。服务端另跑提前确认 9 项、单站 17 项、替代规划 6 项和适配器 2 项均通过，含本机跳过项。测试不作为导航成功次数。
