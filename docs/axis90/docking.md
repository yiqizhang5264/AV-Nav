# 三站关联、语义复核与安全停靠的闭环验证

2026-12-19 · HM3Dv1 val · p53SfW6mjZe:42 · 目标 sofa，检测及复核类别 couch

**结果**　机器人在 t257 获得联合确认，执行抬头恢复水平、前进 0.25 m、STOP。Habitat-Lab 的 ObjectNav 任务在 t259 的 STOP 后结束，成功值 1，SPL 0.274925。工作流使用真实的离散动作和传感器反馈。复看与停靠新增的 70 个动作中没有碰撞。错误实例对照在关联阶段被拒绝。

## 1　实验范围

本次检验从同一触发状态出发，能否完成复核、接近和终止。t0 至 t189 使用既有 run03 记录的 190 个动作，在原生 Habitat Env 里从出生点逐步执行，对 RGB、深度、GPS、罗盘逐步核对散列。t190 读取已审核观测档案、t186 和 t190 的目标证据及原有 Qwen 尺寸先验，重新运行三轮复看，未读取此前的站位或未来动作来控制本次行走。原 96 动作局部预算从 t190 连续计算，整集上限 500。原始 2,000 集评估数据没有改写。

控制器在独立实验工作树执行。使用 RGB-D 和理想相对里程计，核对任务 GPS、罗盘和深度。只保留实际任务所需传感器与测量，关闭 base_explorer、frontier_sensor、frontier_exploration_map、traveled_stairs。没有重建 t0 以来的原策略隐状态或运行整套全局探索。点导航读取原始部署权重和本步归一化深度，在新局部目标处重置。目标真值、合法视点和测地距离没有进入控制器。

|运行|条件|结果|动作数含 STOP|路程 m|SPL|
|---|---|---|---:|---:|---:|
|gold02|按原 run03 整条动作复算计分|成功，与旧记录一致|312|34.1219|0.206439|
|live02|沿用 09 的离散复看控制，停靠调用原生 PointNav|成功|260|25.6219|0.274925|
|native01|从 t190 开始，复看及停靠均由原生 PointNav 提议，经原路段控制器执行|成功|260|25.6219|0.274925|
|wrong02|对 live02 仅换 A 站掩膜，记录错误关联拒绝|t257 拒绝，未到任务终局|257 已执行|25.3719|不计|

gold02 用来核对任务协议。它是此前已成功的开发版本，不能充当原始失败基线。两条成功分支只有一个独立实例，二者对 run03 的描述性差异为少 52 个动作、少 8.50 m、SPL 高 0.06849。多个系统环节及路径均有变化，不能把这些差异归为单一模块效果。没有据此计算全量净恢复或泛化效果。

## 2　控制链与停靠判据

1. [稳定几何及拍摄](pose_fit.md)沿用 stable_route 配置，5 cm 地图、0.25 m 前进、30° 转动、禁止滑移。前两轮 t194、t208 的照片不参加最终判断。只向 Qwen 发送第 3 轮 t224、t244、t257 的原图、框、位姿及几何匹配摘要。
2. [三站关联](association.md)保留双向投影的原 8 cm 深度容差、5 cm 占用单元、24 单元下限、5% 覆盖下限、60% 掩膜一致性和 10% 自由空间冲突上限。没有使用探索性的邻域宽容版本。三站实际到达与取景通过后，A–B、A–C、B–C 全部双向通过。点云共识取自双向通过的边，保留相互支持表面、按原 1.5 cm 规则去重，共 6,966 点。独立保存原历史云 18,420 点，不能将该数字当成真实沙发点数。
3. [联合判定](../../scripts/ch4_assoc_policy.py)要求本轮有效、无冲突、几何连通、模型正常完成且 positive、conflict=no。显式单图 negative 与综合 positive 矛盾时拒绝。在这两条成功轨迹中均实调 Qwen3.5-9B。模型从长软包座面、靠背、金色框架、腿和靠枕判断为 couch，并区分相邻床。空间核验失败直接终止该复核分支，不产生类别负证据。
4. [停靠控制](../../scripts/ch4_sector_live.py)保留原 0.35–0.85 m 点云距离、自由格、朝向误差上限约 15°、当前深度支持至少 20 点且达到 10% 的条件。新适配器还要求共同表面同时符合上述条件，按实际落点更新局部三维机身与地面支撑检查，最近可站立格中心偏差不得超过 3.6 cm。该偏差用于匹配栅格，不是机身离墙距离。原控制器仅看道路格不充分，故增加此硬性否决。停靠不读取模拟器导航网格。
5. 复核时隐去评估测量。每个实际动作交给原生 env.step。只有 STOP 使任务正常结束，且到合法 VIEW_POINTS 的测地距离严格小于 0.10 m，Success 才能为 1。独立语义审计在全部动作冻结之后进行。

|动作前|相机俯仰|历史云距离 m|共同表面距离 m|历史 / 共同深度支持|角误差|到最近合格格心|实际动作|
|---|---:|---:|---:|---:|---:|---:|---|
|t257|−30°|0.9435|0.9434|67.26% / 96.87%|4.41°|2.36 cm|LOOK_UP|
|t258|0°|0.9435|0.9434|62.58% / 88.54%|4.41°|2.36 cm|MOVE_FORWARD|
|t259|0°|0.7168|0.7161|57.62% / 75.84%|5.18°|1.93 cm|STOP|

t258 在本地地图中选择停靠参考点 (−0.40, −7.65) m，动作搜索给出 (−0.498408, −7.680719) m，实际落点 (−0.498408, −7.680719) m。原生 PointNav 建议左转，原有短路段控制器识别出 25 cm 的航点在正前方，通过前进净空和栅格检查后执行前进。native01 在复看中有 40 次 PointNav 调用，8 次建议被保护逻辑改写。停靠中调用 1 次且改写 1 次。不能把最后动作归为 PointNav 自身判断。

## 3　正确关联与错误关联

- live02、native01 的 67 个复看动作散列为 `b6b3027834563769ad918885970a00850978e6fa87d5eeb24321f8636658c873`，与此前 probe09 完全一致。两个完整 260 动作序列散列均为 `5b119ff0e2bc41069328d293c6ef5b67e6d8facf803430c0c504c77991178619`。两次完整 Qwen 请求均为 `108f587a03c9d96df47c24033109114b10c75c245f54e2acbbf642335e5860c6`。两次模型回答都独立生成，未采用旧缓存。
- wrong02 与 live02 前 257 个动作和任务层记录逐行一致。只在最终关联时把 A 的掩膜换成同一张图上已验证的床边分割，包含床、柜等，没有沙发标签。其余相机、深度、分割与图像保持不变。A–B 和 A–C 冲突，B–C 通过。未调用类别复核，没有进入停靠，没有 STOP。历史标签只用于标定负对照，没有作为判别输入。该对照检验错误关联，未覆盖两个外观相似的同类实例、所有视点共同误分等情况。
- t0 至 t189 的既有前缀有 18 次模拟器碰撞标记，t190 之后无新增碰撞。全程 25.6219 m，其中前缀 19.1219 m、复看 6.25 m、接近 0.25 m。terminal 审计逐动作核对了轨迹、STOP、语义答复、预算、SPL、最终位姿与画面。
- 事后测量显示 t257 的合法视点距离已是 0.04269 m，控制器仍因为两种表面距离约 0.94 m 而继续接近。t259 为 0.05835 m。两种距离衡量对象不同。该轨迹不能证明最后 0.25 m 是成功的必要条件。未执行直接 STOP 对照。
- 独立重放的终点原图与实时图逐像素一致，真实 561 号沙发有 63,501 个可见像素，底边 382 个像素触边。t257 的复核照片完整，水平停靠画面下缘有截断。停靠照片未送入联合复核。对终点深度支持的投影像素去重后，历史云有 5,836/9,903 落在 561 上，共同表面为 4,670/4,975。共同表面具有较高的本例纯度，也覆盖较少的像素。该结果不等于跨场景准确率。

## 4　资源、失败运行及索引

- 服务器目录为 /home/zyq/AV-Nav/runs/ch4_assoc_dock_20261219a。研究目录入口为 /home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/chapter4/ch4_assoc_dock_20261219a。每个分支的 run.json、task.json、settings.json、active/events.jsonl、motion.jsonl、result.json、checked.json 分别记录命令和提交、Habitat 配置与数据散列、模型、决策、逐步指标、终局与审核。两条正分支另存 qwen.json、stop.png、stop_inputs.npz。verify_native01 和 verify_live02 的 terminal.json 保存独立审计。
- 实验提交 80520fb，原生环境核验 5c8b228，终局审计 6549b49。HM3Dv1 数据行与完整合法视点列表均校验散列。episode SHA-256 为 `2d374308637a96fc3cc39c53e42055cf3b9cada949d83d0f5b1264f4e261c998`。Habitat 任务种子 100，推理设置 0，Orient Anything V1 子进程沿用 425。GPU 为 RTX 6000 Ada，Torch 2.6.0+cu124。Qwen 用上次同一份 BF16 权重，在隔离环境 CPU 单请求推理，live02 和 native01 分别为 94.93 s 和 105.66 s，另有约 3–4 s 加载。实际控制片段耗时各 137.50 s 和 143.88 s，未验证 GPU 在线时延。
- gold01 因 .basis.glb 文件名解析错误未进入评估，改用原数据行场景名和视点列表校验。linked01 检出服务与策略模块来源不同，分开绑定冻结的感知包和部署策略。linked02 因包围框有小于 0.01 像素的差异及掩膜差异，未命中完整请求缓存，按约束终止。live01 和 wrong01 加载时显存不足，改为错峰实跑。原始失败记录未删除或覆盖。native01 期间 SSH 连接中断，服务器进程继续运行，终局文件和独立审计均已复核。
- 本地原图索引 D:/zyq/AV_nav/runs/ch4_assoc_dock_20261219a/dock.html。三站像素散列与历史 09 原图一致，两次 STOP PNG 散列也一致。[本地查看器生成脚本](../../scripts/ch4_assoc_dock_view.py)独立于推理。
- 本地 194 项测试，193 项通过，1 项依赖 OpenCV 跳过。服务器 8 项关联测试和 2 项 VLFM 适配测试通过。保留独立分支 research/ch4-axis90-20261219，没有更改原始策略或基线资产。

## 5　复现

在上述分支的独立工作树运行以下命令。预先检查各卡余量，逐个运行。验证前缀只读取既有资产，使用新的输出目录。

```bash
set -e
S=/home/zyq/AV-Nav/runs
P=/home/zyq/miniconda3/envs/vlfm/bin/python
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
E=$S/ch4_full_s42_20261218_a/run03
F=$S/ch4_first_view_20261219a/prefix01
U=$S/ch4_assoc_20261219a
W=$(mktemp -d "$S/assoc_docking_repeat.XXXXXXXX")
export CUDA_VISIBLE_DEVICES=0 CH4_OA_GPU=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet CH4_FRAMING=stable_route
"$P" -B scripts/ch4_assoc_env.py "$R" "$E" "$W/gold02"
"$P" -uB scripts/ch4_assoc_run.py "$R" "$E" "$F" "$U" "$W/live02"
"$P" -uB scripts/ch4_assoc_run.py "$R" "$E" "$F" "$U" "$W/wrong02" --inject --cache "$U/cpu01/09_linked_semantics.json"
"$P" -uB scripts/ch4_assoc_run.py "$R" "$E" "$F" "$U" "$W/native01" --native
for j in live02 wrong02 native01; do
  "$P" -B scripts/ch4_assoc_terminal.py "$W/$j"
  if test -f "$W/$j/branches.json"; then
    "$P" -B scripts/ch4_first_eval.py "$R" "$E" "$W/$j/branches.json" "$W/verify_$j" --save-instances
    "$P" -B scripts/ch4_assoc_terminal.py "$W/$j" "$W/verify_$j"
  fi
done
```
