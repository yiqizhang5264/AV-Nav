# 跨轮次复看预算与实测取景修正

2026-12-20 · HM3Dv1 val · p53SfW6mjZe:42 · 目标 sofa。该集曾用于开发。t 从零开始，代表执行动作前的观测，STOP 计入总动作数。

## 修正后的自然终局

**整集成功，原生导航在 t242 执行 STOP，未进入联合语义复核。** 本轮从出生点 reset，没有读取旧动作前缀。原历史图像和模拟器真值仅供事后审计。

|指标|上一轮 run04|本轮 live01|
|---|---:|---:|
|Habitat 成功值|1|1|
|动作数（含 STOP）|313|243|
|路程|30.304 m|24.838 m|
|SPL|0.232448|0.283607|
|终点到合法视点|0.03811 m|0.04202 m|
|触发次数 / 累计轮数|2 / 5|1 / 3|
|新控制器接管动作 / 里程|129 / 10.488 m|51 / 4.966 m|
|联合 Qwen 请求次数|0|0|
|全部碰撞 / 接管时碰撞|9 / 1|19 / 1|

时间线如下。

1. t185、186、189 执行原地探测转向。t190 自动接管，关联 t186 和 t190，初始点云 3,106 点。第一轮 t195 拍到 A，t205、t212 发生重规划。原生对象地图 t219 起有可用目标。
2. t221 第三轮 A 通过取景。t222 B 因几何变化使用唯一一次替代。t237 实拍 B 的右边缘有 210 个沙发像素，完整网格有 93/1,165 顶点越界，最右投影为 x=707.43。即使外包框预测右界仅为 606.46，检测框仍触及 x=640，现场正确拒绝，恢复水平。未获得完整末轮照片，不能拿其他轮补图。
3. t239 新提议与历史表面匹配 365 个单元，反向覆盖 473/510，投影一致率 89.90%。继承已用的三轮，不重启。这里有共同来源框，中心差仅 10.43 cm，旧规则也能处理。**新增的跨轮次识别能力主要由旧 t258 的同输入回放证明。** 当前 B 站拒绝发生在到站时，末轮复投影机制由另一组冻结照片验证。
4. 原策略 t238 左转，t239 至 t241 前进三步。t242 无新检测框，原生对象点云仍有效，控制器记录点距离 0.57125 m，Habitat 到合法视点距离 0.04202 m。7 次 Qwen 请求包括 5 次尺寸估计与 2 次原生单图复核。没有通过复看分支授权 STOP。

两次自然运行在复看接管前的 t48 就分叉，上一轮前进，本轮左转。无法由两次结果推出修正节省了 70 步或提升了 SPL。此次碰撞总数增多，其中 18 次出现在原策略控制阶段，复看阶段一次发生于 t215。与更早的 12 月 18 日自然运行比较，动作首次差异发生在 t190，虽然触发帧和初始点数相同，本次估计长度 1.40 m，彼时 1.60 m。不能把受不同观测和估计影响的轨迹当作控制变量实验。

- live01 的策略版本为 `24fd81b7a0ab7bf8ed0f067111e944bdffa73ce9`，单集 500 步上限，seed 100，全局 15 cm、局部 5 cm。使用 `/home/zyq/miniconda3/envs/vlfm/bin/python`，策略 GPU 1，YOLOv7 GPU 0，MobileSAM GPU 3，OA V1 自动选择其他设备。CPU 本机 Qwen3.5-9B bf16，配置与实际权重见 G/chat01、G/vis02 的 plan.json。耗时 1,787.7 秒，资源环境不同，不与上一轮比较速度。专用服务均已释放。
- 逐集身份、出生点和分片与 run04 完全相同。Episode SHA-256 为 `2d374308637a96fc3cc39c53e42055cf3b9cada949d83d0f5b1264f4e261c998`。场景分片 SHA-256 为 `0ec2b96c1d1c048f1ffd1f24a10c97872ace7b6688cdc9f98c51e06527a87fc2`。动作 SHA-256 为 `6cc524a7c1b1e7bdf5614e649edfcc8a6d3b9e1ccd8339a93ebdfb0fe91852bf`。独立 Habitat 核查通过全部 243 步的 RGB、深度、GPS、罗盘散列，独立语义检查 40/40 帧匹配。
- 服务器 G 为 `/home/zyq/AV-Nav/runs/ch4_evidence_guard_20261220a`，现场数据在 G/live01，输出见 G/audit_live01/audit.json、G/audit_live01/control_cost.json、G/replay_live01/golden.json、G/sem_live01.json。可视化见 G/trajectory.html 和 G/mechanisms.html，本地副本在 `D:/zyq/AV_nav/runs/ch4_evidence_guard_20261220a/`。完整网格核查输出另存于本地 audit_live01/mesh_offline.json。

## 证据范围

原始自然轨迹见[上一轮报告](birth.md)。两项机制在原始轨迹上分别检验。阻止 t258 的重复启动会改变后续动作，不能把旧轨迹中的 t271、t295、t308 当成修复后必然获得的三张图。

|固定输入|旧逻辑|新逻辑|判定依据|
|---|---|---|---|
|t257 退出后 t258 再提议|注册 instance2|继承 instance1 的三轮记录并暂缓|历史表面与当前掩膜对应，间距 0.45348 m|
|C 站 t248、257|截断，拒绝|仍拒绝|两张都存在边界掩膜，离线完整网格分别有 415 和 219 个顶点越界|
|旧第二个编号的末轮三站|t295 复投影越界，整组退出|三站通过取景，后续独立空间关联未通过|实测联合点集无越界，两个方向的掩膜一致率不足|
|此前成功的另一组三站 cap09|空间关联通过|取景与空间关联通过|独立正例，来自同一集的另一条轨迹|
|替换 cap09 的 A 掩膜为旁边床体|空间关联冲突|取景拒绝，另行计算空间关联也冲突|同位置、同图、不同分割对象|

固定输入检验不调用模型来弥补不合格图像。表中“通过取景”不代表类别正确、允许靠近或导航成功。

## 机制一　以实测表面继承复看预算

[控制器](../../scripts/ch4_evidence.py)按楼层地图对象维护历史。每次退出，在已有来源框、中心、上次位姿、轮数以外，保留本次关联实例的实测点。每个 5 cm 单元保留一个实测样本，最多三次激活。当前帧只取本次检测框的 MobileSAM 深度连通表面，避免拿已与历史融合后的点集证明自身。

对历史实测点投影到当前帧，每条像素射线只保留最近的历史样本。设深度一致的射线数为 D，在当前掩膜内且深度一致的数目为 M，历史表面明显位于当前深度前方的数目为 F。深度容差沿用 8 cm。设历史和当前单元数为 H 和 N，当前点到历史表面 8 cm 内的单元数为 R。计算

\[
a=M/\max(1,D),\quad f=F/\max(1,D+F),\qquad
c=\min\{M/H,R/N\}.
\]

强对应要求双方支持单元数至少 24，覆盖率 c 至少 5%，一致率 a 至少 60%，自由空间冲突率 f 至多 10%。明显冲突、多个候选、只有弱证据或仅中心接近均不能强行认领身份。退出瞬间的截断片段可阻止立即重开，不能提供正向授权。已有来源框或中心接近只提供待核查线索。匹配完成后，再检查三轮上限、20 步间隔及 0.5 m 位移。判断同一实体时允许原地改变朝向，最终独立复核仍有 0.25 m 站间距要求。

t258 实测 H=998、N=459、M=335、R=401，a=66.07%，f=0.59%，当前表面反向覆盖率 87.36%。原来的 45 cm 门限未放宽。即使原生对象地图已有候选，复看控制器也不能据此批准 STOP。

局限在于无共同表面、无共同来源框、中心又显著漂移时仍可能分裂编号。相邻同类目标也可能被暂时搁置。需要独立场景验证误合并与重复启动的权衡。

## 机制二　区分推测包围盒与实际画幅

规划时保留有向包围盒和原有理想视点、替代点、机身检查。实际拍摄仍须通过到达、侧边近障、深度支持和检测框截断检查，补充原始及深度连通掩膜触边拒绝。最终复验只允许使用末轮的有效指定站。

记历史实测点为 H，站点 i 的深度连通掩膜反投影为 Pᵢ。对每一站相机，检查

\[
\mathcal P=H\cup\bigcup_i P_i,\qquad
\forall j,\ p\in\mathcal P:\quad
0.5<z_j(p)<5,\quad \pi_j(p)\in [0,640)\times[0,480).
\]

外包体的近远深度越界仍然拒绝。若仅有先验推断出的角点在水平方向或竖直方向越界，须确认实测表面全部投影在画内、相应掩膜外侧相邻边界有深度、每站存在历史支持、至少两站与历史强对应且没有冲突。提交下一步的定位框使用实测掩膜边界。新判据不把未知空间当成已观测表面，也不能证明视野外没有任何未建模部分。

首版尝试要求每站都独立强匹配历史并集，误拒了历史正例 cap09。历史并集包含不同角度可见的不同局部，单张图难以解释全部历史。最终方案在组内要求两站强锚定，并保留[原双向关联](../../scripts/ch4_assoc.py)的全组连通与冲突否决。当前组内各站仍须分别提供历史表面支持，任何单独一张都不能独自授权。未更改点对门限、Qwen 语义判据、双云停靠条件、最大动作预算和 Habitat 计分。

t295 的末次包围盒投影左界为 −12.87 px。模拟器完整沙发网格 1,165 个顶点的水平区间为 93.0 至 521.7 px。该网格仅用于运行后核查，包含被遮挡面，说明画幅容纳性，不能证明不存在遮挡。10 次实拍中仅 t248、t257 发生完整网格越界。

## 为什么独立空间关联仍有拒绝

下表按实际站名标记，拍摄顺序是 C、B、A。原代码内部以 A、B、C 顺序编码三张输入图，已按日志还原。重新计算的六个方向均与控制器一致。

|站点|时间|掩膜像素|其中沙发|其中抱枕|其中床|
|---|---:|---:|---:|---:|---:|
|C|271|52,602|49,703|2,586|95|
|B|295|81,033|49,506|27,083|2,695|
|A|308|52,891|35,178|16,738|49|

|离线干预，仅改变掩膜|B 投向 C|A 投向 C|原空间关联判据|
|---|---:|---:|---|
|无|55.48%|56.19%|证据不足|
|三站移除抱枕像素|85.12%|79.72%|通过|
|三站移除床像素|55.48%|56.19%|证据不足|
|仅 B 移除抱枕像素|85.17%|56.19%|通过|
|三站采用目标真值掩膜|99.34%|99.24%|通过|

仅 B 移除抱枕后，B、C 双向通过，A 仍经 B 连到整组。原判据要求没有冲突且双向通过的边构成连通图。这里的 60% 是深度一致样本中落入对方掩膜的比例阈值，和检测分数不同。单独去除 A 或 C 的抱枕均未使整组通过。该实验说明附着物的分割归属影响这组三视角对应，不能推断在线移除抱枕有同样效果。未向在线方法加入物体类别特例，也没有使用真值重试联合复核。

## 实现与可复查记录

代码分支 `research/ch4-axis90-20261219`。新入口 [ch4_evidence:install](../../scripts/ch4_evidence.py)，沿用 [ch4_birth](../../scripts/ch4_birth.py) 的从出生点执行框架。在 [ch4_sector_live](../../scripts/ch4_sector_live.py) 增加可覆盖的预算查询，在 [ch4_assoc_policy](../../scripts/ch4_assoc_policy.py) 拆出处于联合复核前的取景检查。旧入口仍走原策略。未改动 external/vlfm、历史复现目录、评测数据和原运行结果。

- Z 为 `/home/zyq/AV-Nav/runs/ch4_birth_s42_20261219a`，原始轨迹 Z/run04。
- G 为 `/home/zyq/AV-Nav/runs/ch4_evidence_guard_20261220a`。固定输入见 G/replay04，预算与取景回放见 G/check03，空间关联干预见 G/overlap03/leave_class_out.json。G/mechanisms.html 为离线交互面板。
- [重建](../../scripts/ch4_guard_rebuild.py)使用同一 MobileSAM 权重、JPEG 传输、同一批原始框与 313 步已冻结动作。replay01、02 用进程内分割，5 个时间点与旧记录存在微小差异，切换 cuDNN 确定性设置未消除差异。replay03 在视觉服务就绪前退出。replay04 改回独立服务后，四类传感器逐步散列匹配，所有可核查的掩膜边界或面积记录一致，24 次点云更新的匹配结果、索引、点数和召回比一致。旧日志未保存所有掩膜逐像素散列。
- [机制回放](../../scripts/ch4_guard_check.py)的 check01 在 t269 同步换轮时错误纳入上一轮照片，check02 缺取景模式，均中断。check03 修复了审计器并按事件顺序重建最终计划。预算测试以第一编号退出时冻结的历史为准，后续旧轨迹查询不代表新策略实走。
- [关联诊断](../../scripts/ch4_guard_overlap.py)独立使用已冻结原轨迹。overlap01 起点不符合触发记录，overlap02 检查未归一化四元数时失败。overlap03 比较传感器四元数分量并按单位旋转核对，最小原始点积 0.999998775，最小归一化点积约 1，三张 RGB 散列与原图相符。未修改运行中仿真器。网格审计脚本为 [ch4_guard_audit_mesh](../../scripts/ch4_guard_audit_mesh.py)，本地结果在 `D:/zyq/AV_nav/runs/ch4_birth_s42_20261219a/audit_run04/mesh_offline.json`。
- 本地执行 `python -m unittest discover -s tests -v` 共 204 项，203 项通过，1 项缺 OpenCV 跳过。服务器补测该文件两项均通过，新增的 7 项机制测试也在服务器通过。

### 重现说明

下列命令以独立新输出目录 O 运行冻结输入回归和新策略。需先按冻结的服务启动配置提供已就绪的服务路径 Q 与 V。专用服务已经释放，用新服务运行，旧目录保留作追溯。固定输入回放中使用 vis01 对应的 MobileSAM 配置，在线运行使用 vis02 配置。实际 GPU 选择需符合当前空闲资源。原运行未覆盖任何旧目录。

```bash
cd /home/zyq/AV-Nav/runs/worktrees/axis90-24fd81b
P=/home/zyq/miniconda3/envs/vlfm/bin/python
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
S=/home/zyq/AV-Nav/runs
Z=$S/ch4_birth_s42_20261219a
G=$S/ch4_evidence_guard_20261220a
U=$S/ch4_assoc_20261219a
W=$S/ch4_assoc_dock_20261219a
O=$(mktemp -d "$G/recheck.XXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CH4_FRAMING=stable_route
"$P" -B scripts/ch4_guard_check.py "$Z/run04" "$G/replay04" "$U" "$W/native01" "$O/check"
export CUDA_VISIBLE_DEVICES=1 CH4_SAM2_BATCH=16 CH4_OA_GPU=auto CH4_INITIAL_CAPACITY=1000000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
unset CH4_SAM2_GPU
"$P" -uB scripts/ch4_single_env.py "$O/live" --services "$Q" --vision-services "$V" --gpu 1 --voxel .15 --hook ch4_evidence:install
```

以下只需已落盘数据。关联干预脚本读取已经冻结的空间关联结果和离线标签，不改写任何相机图像。审计原有自然运行也可直接使用此命令，不需要重新启动 Qwen。

```bash
cd /home/zyq/AV-Nav/runs/worktrees/axis90-ee07a54
export CUDA_VISIBLE_DEVICES=0
"$P" -B scripts/ch4_guard_overlap.py "$Z/run04" "$G/replay04" "$G/check03" "$G/overlap03" --analyze --result "$O/ablation.json"
"$P" -B scripts/ch4_review_semantics.py "$R" "$G/live01" "$O/sem.json" --frames "$O/frames"
"$P" -B scripts/ch4_assoc_env.py "$R" "$G/live01" "$O/replay"
"$P" -B scripts/ch4_birth_check.py "$G/live01" "$Z/run04" "$G/chat01" "$O/replay" "$O/sem.json" "$O/audit"
```

下一阶段优先在同类邻物和贴合物体的独立开发样本上验证误合并与误拒。现阶段尚无证据支持扩大为全量性能结论。
