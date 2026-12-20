# 单视点复核与停靠授权的证据检查

2026-12-20 · HM3Dv1 · p53SfW6mjZe:42 · 机制诊断

**结论**　现在允许预先只规划一站的复看使用一张指定 RGB 做语义复核。一次真实的单图模型肯定回答同时对应一份以床为主的共享点云。最终版在送图前拒绝这张照片，保留两次有可靠几何支持的单图请求。两次都来自同一物理位置。没有进行新的自然终局评估。

## 在线控制

入口为 [ch4_evidence:install](../../scripts/ch4_evidence.py)，提交 5beb8a5447fbb341f063496762dd1f6fca31829c。此前每站两个替代的限制保留。没有修改 BeliefMapNav 原仓，未启用跨位置历史身份核或改写原生对象点云。

1. [make_plan](../../scripts/ch4_sector_review.py) 先选可行的 A、B、C。三个点两两间距都小于 0.25 m 时合并成一站，选择一个代表。冻结当轮站数、轨迹身份和代表站。某站因不可达或截断可以替代至多两次。已计划两站或三站的本轮缺图，不能改用一张照片通过复核。进入新轮重新规划时旧指定照片失效。
2. 在本次激活时用 trigger_view 保存一次已选检测框的掩膜、相机标定、相对位姿和深度，绑定楼层、实例、时间与检测索引。后续更新不会覆盖该快照，避免当前图加入在线点云后自行证明身份。跨轮仍保留本次激活的参考。当前站须有唯一可绑定的目标检测与有效掩膜，实拍无触边，历史和当前实测点均在画幅内。缺失或有歧义时交还原生控制。当前实现不会在完全无框时让 Qwen 猜目标。
3. 新观测至少平移 0.25 m，或偏航、俯仰之一变化至少 30°。原地旋转仍只算一站。先验证冻结表面与当前表面，再用 [direction](../../scripts/ch4_assoc.py) 做候选触发帧和当前帧的双向投影。每方向深度容差 8 cm，至少 24 个匹配的 5 cm 单元，源表面覆盖至少 5%，深度一致射线中落入掩膜的比例至少 60%，自由空间冲突率至多 10%。遮挡和无效深度不贡献正证据。
4. **新增拒绝条件**　同一家具组合可能在两张图中都被掩膜粘连。image_support 在当前照片坐标下，对掩膜像素和各方向的匹配像素分别取横纵坐标的第 25 到 75 百分位区间。每方向的两个矩形交集都须包含实际匹配点。只有边缘相交时返回 peripheral_overlap。此检查只能否决，不给关联加分，不修剪点云。四分位数是开发阶段选择，可能错拒真正只有局部重叠的物体，无法排除中心也被污染的情况。
5. [single_request](../../scripts/ch4_assoc_review.py) 使用一张原始指定站 RGB、实测掩膜外接框、位姿与目标名。历史及途中 RGB 不参与最终复核。当前站无须再次达到原生 0.80 门槛。必须给出可见特征、替代类别与限制。仅当 verdict=positive、basis=target_parts、conflict=no 且返回结构完整时，[verify](../../scripts/ch4_assoc_policy.py) 才可进入停靠。明确负例写入原有临时负面记忆，矛盾或证据不足交回原生策略。原生 Qwen 仍可独立确认。
6. 最终 STOP 仍由现场机身、通行、朝向和可见深度证据约束。历史跟踪云和共同支持云须同时通过，模型肯定回答不能直接发 STOP。[审计](../../scripts/ch4_birth_check.py) 将此类终局独立标记为 verified_single_dock，区别于多站停靠与原生终局。

## 复核实验

对服务器 2026-12-18 至 20 的 25 份有 station_order 的历史 active/events.jsonl 逐行计数。三站 130 条，两站 2 条，单站 0 条。包含重规划、复用轨迹及诊断运行，不能当作独立 episode 或全量发生率。清单为 J/orders.json。

[单站探针](../../scripts/ch4_active_single_probe.py) 把 Z/run04 两次激活中的全部 10 次历史实拍各自放入一次单候选规划，按拍摄时刻截断跟踪历史。原轨迹各轮均为两站或三站。测试限制了候选池，不复现自然单站触发或新的导航路线。旧轨迹的 t258 在现行预算连续性规则下也会被拒绝，本次只检验其保存的输入。时间步从 0 起算。表中为最终版本。

|参考帧|实拍时间|当前检测分数|处理结果|
|---|---|---|---|
|181|186、201|无|无可绑定的当前掩膜|
|181|220|0.8813|初次表面关联为 52.44%，低于 60%|
|181|234|0.7769|双向一致率 82.22% 和 77.90%，但共享证据集中在边缘，拒绝|
|181|248、257|0.8984、0.9185|到站实拍截断|
|258|269、271|0.9443、0.9438|两次独立的单图请求均判为沙发，到停靠入口即终止|
|258|295、308|0.8633、0.8955|逆向一致率 49.91% 和 50.99%，拒绝|

**为何不能仅依据 t234 的回答停靠**　初版 4f57fb1 与探针修正版 edcfdfd 用 t181 的 0.3203 弱检测作为历史参考。Qwen 仅收到 t234 一张 RGB，认为其长坐垫、靠枕与木框支持沙发，同时提到床的可能。实际沙发 561 有 43,260 像素。事后 Habitat 回放发现，正向 1,854 对匹配中有 1,176 对同属床 553，逆向 2,446 对中有 1,480 对同属床。按控制器实际的 1.5 cm 去重顺序重建出 1,394 个点，792 个床点，511 个沙发点，86 个靠枕点，4 个地毯点，1 个未标注点。没有证据证明机器人已停错，此处暴露的是停靠依据污染。

最终版在 t234 测得当前掩膜 x 的四分位区间为 [242,429]，两个方向匹配点在当前图的横向区间为 [134,173] 和 [136,182]。两方向有效交集计数均为 0，送图前拒绝。此规则由本例启发，不能用本例证明泛化。

**保留的正例**　t269 与 t271 相机位置相同，来自旧轨迹不同轮，距 t258 约 0.50 m。共享点云分别有 4,042/4,083 和 4,043/4,085 个沙发点。服务端核对每次只有该照片的 PNG 哈希，均返回 target_parts、no、positive。两张照片不是两个独立视点。低于 0.80 的最终版正向分支由 0.53 合成单测覆盖，尚无真实低分自然单站成功证据。

**漏复核风险**　t220 的 5,569 个正向匹配里有 5,494 个同属沙发，t295、t308 的逆向匹配中也各有 21,724/22,026 和 12,116/12,263 个同属沙发。这是已匹配点的纯度，分母不同于投影一致率。当前策略仍保守拒绝，不据此放宽条件。所有真值只出现在事后评估中。

## 数据、代码与复查

- 服务器共同根目录为 /home/zyq/AV-Nav/runs。J 为 ch4_active_single_20261220a，Z 为 ch4_birth_s42_20261219a，G 为 ch4_evidence_guard_20261220a，U 为 ch4_assoc_20261219a。R 为 /home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research。
- Z/run04/active/events.jsonl 的 SHA-256 为 6156e886c19b2de7b94bb3571dbb94b8745869a43f04ac7c346616ee2764fdff。帧散列见 G/replay04/rebuild.json。HM3Dv1 episode SHA-256 为 2d374308637a96fc3cc39c53e42055cf3b9cada949d83d0f5b1264f4e261c998，分片为 0ec2b96c1d1c048f1ffd1f24a10c97872ace7b6688cdc9f98c51e06527a87fc2。
- J/infer02、chat02 对应 edcfdfd 的首轮探针。J/dry03、dry04、infer03、chat03 对应 5beb8a5。各步的 probe.json 保存请求和判断依据。chat02、chat03 分别完成 1 和 2 次请求，服务均已释放。Qwen3.5-9B 快照 c202236235762e1c871ad0ccb60c8ee5ba337b9a，CPU bf16，16 线程，温度 0，种子 0，torch 2.10.0、transformers 5.4.0。三次推理 49.03、45.10、52.88 s，不能外推到 GPU 在线开销。
- J/audit01、audit02 保存离线 Habitat 0.2.5 实例帧，分别由 edcfdfd、5beb8a5 的 ch4_first_eval.py 生成。两次共核对 8 个时刻的原始 RGB 散列。J/match_01.json、match_02.json 为 [b903ec4 事后核查脚本](../../scripts/ch4_active_single_audit.py) 的结果。重建计划已与两次实际计划逐项比对。审核代码与在线控制器隔离。
- 首次 dry01 未加载历史构图模式，已在 edcfdfd 修复。首次 chat01 因默认 transformers 4.57.6 无法导入模型，改用 U/cpu_mirror 的既有依赖，没有改写环境。最终本地 233 项测试中 232 通过，1 项 OpenCV 测试跳过，服务器对应适配器文件 2 项均通过。服务器单站专项 17 项通过。

复现时使用该分支的 b903ec4 或含同一代码的后继文档提交。P 为 /home/zyq/miniconda3/envs/vlfm/bin/python，OUT 指向新目录。模型服务使用固定快照与独立依赖，另设终端运行，ready.json 出现后才能执行带 --service 的命令。省略 --service 可只验证几何决策。

```bash
export CH4_FRAMING=stable_route PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH="$U/cpu_mirror" HF_HUB_OFFLINE=1 /home/zyq/miniconda3/envs/strive-qwen/bin/python -Bu scripts/ch4_local_chat.py "$OUT/chat" "$MODEL"
```

```bash
"$P" -Bu scripts/ch4_active_single_probe.py "$Z/run04" "$G/replay04" "$OUT/a" --activation 1
"$P" -Bu scripts/ch4_active_single_probe.py "$Z/run04" "$G/replay04" "$OUT/b" --activation 2 --service "$OUT/chat"
touch "$OUT/chat/release.request"
for k in a b; do
  "$P" scripts/ch4_active_single_audit.py "$Z/run04" "$OUT/$k" "$OUT/$k.plan.json"
  CUDA_VISIBLE_DEVICES=2 "$P" scripts/ch4_first_eval.py "$R" "$Z/run04" "$OUT/$k.plan.json" "$OUT/$k.poses" --save-instances
  "$P" scripts/ch4_active_single_audit.py "$Z/run04" "$OUT/$k" "$OUT/$k.match.json" --archives "$G/replay04" "$OUT/$k.poses"
done
```

下一次自然开发评估需区分初始计划站数、有效站数、空间拒绝原因、单图请求、单图停靠授权、原生接管和最终 STOP 来源。若没有自然单站，保留零触发结果。
