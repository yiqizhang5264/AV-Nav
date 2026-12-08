# p53SfW6mjZe 的马桶搜索分支实验

2026-12-08。第 91 集从策略步 t317 分叉，第 50 集从 t386 分叉。t 从 0 开始。两个原始 episode 均在 500 步终止，失败、SPL 0。两个备选都通向同一间摆有床的房间，显露的是同一个合法马桶 #202。它们构成一组户型内的时机和视点对照。

## 历史位置与比较条件

从原始两张独立的前沿标记面板读取已选黄圈和备选红圈，用房间面板邻域票确定唯一卧室色红圈。地图图像原点 (500,500)，比例 20 像素/m，像元中心策略坐标为 `((500-row-0.5)/20, (500-column-0.5)/20)`。已选点另从图题读取，两个来源相符；备选取像元中心。圆心定位、量化和投影使坐标有误差。以期初位姿和航向换算为世界 XYZ，取分叉时楼层高度。两处备选点均已经在 navmesh 上，投影位移为 0。50 原选点投影移动了 0.166 m。

|Episode、决策步|原图路径末尾|原选策略 XY（图题）|卧室色备选策略 XY（估计）|剩余动作|
|---|---|---|---|---:|
|91，t317|`merge_images/56/317.jpg`|(7.3177, −3.8177)|(−6.625, 4.225)|183|
|50，t386|`merge_images/15/386.jpg`|(7.05, −1.10)|(−5.775, 7.725)|114|

三条分支分别复演历史剩余动作、承诺原前沿、承诺备选前沿。两个承诺臂使用相同的 Habitat-Sim 0.2.5 真值网格跟随器、0.25 m 抵达容差、等量端点环视（抵达朝向与 11 个左转 30°）及相同的剩余动作上限。两臂抵达时间不同。每一动作后都读取 640×480 实例相机。目标身份以任务目标集、语义表和运行时语义实例共同认证。三臂复演同一历史动作前缀，分叉时 RGB、实例图及位姿相同。历史画面绝对及相邻错帧对照通过，RGB 匹配 MAE 第 91 集 0.468，第 50 集 0.524。两条历史余程的原始最终测距误差为 0。原始行为此处确实在客厅和用餐区附近，卧室色终点均以区域 4 的物体像素占多数，可见 bed、door、dresser。合法马桶 #202 属于相邻视野中的区域 5。两集均取得了可由 RGB 独立查看的全景。

|Episode、分支|根到前沿最短路 m|执行至抵达步数|沿途最小合法视点距离 m|首见 #202|所有观测的最大目标像素|
|---|---:|---:|---:|---|---:|
|91，原始余程|—|—|9.893|无|0|
|91，承诺原选|2.750|17|10.593|无|0|
|91，承诺备选|17.997|105|1.479|t431，环视|1,677|
|50，原始余程|—|—|10.057|无|0|
|50，承诺原选|2.157|15|10.069|无|0|
|50，承诺备选|15.724|102|1.360|t497，环视|70|

第 91 集的备选终点与第 50 集的备选终点相距约一米。同一卧室内，决策起点、终点朝向、几何视线和剩余预算有别，不能仅用卧室类别解释两者差异。表中路线收益包含承诺走向前沿及抵达后环视的作用。可见帧全部发生于环视阶段。没有把两者的收益都算给前沿排序。

另做了提前环视反事实。沿各条备选路线，在抵达前第一次达到最小合法视点距离时，连续执行 11 个 30° 左转，连同原朝向共检查 12 帧。第 50 集 t445 的姿态距合法视点 1.360 m，12 个方向的合法实例均为 0 像素。第 91 集 t375 的姿态距合法视点 1.479 m，12 向最高仅 1 像素。真值挑出的最近途经点也未提供优质视线。这个取样没有遍历沿路的所有位姿。[提前环视脚本](route_early_views.py)

又从原始历史轨迹的两个早期位置独立检查。第 91 集真实 t104 已在后来卧室备选前沿的 1.809 m 内，此处距最近合法停车视点仍有 5.089 m。原朝向 0 像素，从该姿态开始的 12 个水平朝向只有左转第 8、9 次各见 #202 一像素，其余为 0。第 50 集真实 t233 距后来卧室备选前沿 1.381 m，距最近合法视点 5.649 m，12 个朝向均为 0。两个历史根帧均通过绝对误差与错帧对照，MAE 分别为 0.445 和 0.466，与历史距离轨迹误差均为 0。预设达到 100 个合法实例像素时继续检查检测链，实际触发数为零。这排除了原地水平转动在这两个特定早期姿态带来清晰目标的可能，尚未检验从这里移动到另一观察点的收益。

## 目标出现后的实际检测、复核和点云

对备选路线出现合法目标的全部五帧运行历史 YOLOv7 阈值 0.80 及 GroundingDINO 回退阈值 0.40。其余各帧以及两个对照臂通过了语义相机逐步筛查，均无合法实例像素。

|Episode、步|#202 像素数|原模型检测结果|
|---|---:|---|
|91 t431|1,618|YOLO 0.459，框 IoU 0.508，低于保留阈值；DINO 无保留框|
|91 t432|1,068|两级均无保留框|
|91 t433|1,677|YOLO 0.843，保留；框 IoU 0.485|
|50 t497、498|68、70|两级均无保留框，合法目标外包框宽度均仅 5 像素|

第 91 集 t433 经真实 MobileSAM 和部署 Qwen3.5-9B 继续复核。YOLO 框取实际服务的浮点坐标约 (540,280)–(591,333)，合法实例外包框取 (524,281)–(573,333)，均为原始整帧像素。SAM 输入原始整帧和未四舍五入的 YOLO 框。**掩膜指标在完整 640×480 图上计算**，未裁剪或在框内重新缩放。真值为 `semantic_id == 202`。SAM 的 1,351 个像素中，1,342 个属于 #202。纯度为 1,342/1,351 = 99.33%，召回为 1,342/1,677 = 80.02%，IoU 为 1,342/(1,351+1,677−1,342) = 0.796。SAM 与真值重叠像素的深度中位数为 3.753 m。Qwen 接收整帧及红色 SAM 轮廓，返回 yes，提到卧室门外白色马桶。偏边条件为假。

以空对象表为条件，将同帧数据交给原版对象地图。按配置腐蚀 5 次，应用归一化深度过滤，调用原 `update_map`、`update_explored` 和 `get_best_object`。5 个种子均保留 545 个点，取近点策略 XY (−6.46049, 8.43165)。反投影到原图 (551,293)，原生深度 3.711 m，实例确为 #202。此实验建立目标身份与几何取点的联系。它不恢复整条反事实轨迹的历史误检、空间黑名单或重检状态。

## 真实局部控制与可恢复性

- 第 91 集在 t433 尚余 67 个动作。保留检测、复核及点云实际给出的点，固定该目标，复演到三传感器像素和位姿一致的分叉状态。目标较备选前沿变动 4.210 m，部署控制器会重置 PointNav。使用原权重、真实归一化深度、GPS/指南针、原 1 m 内前进与 STOP 条件，并记录 2 m 内接近计数。行走与旋转均通过 Habitat 原生动作执行。第 t459 步，在距离策略目标点 0.592 m 时触发原近距 STOP；2 m 内累计计数为 7。合法停车视点距离 0.0333 m，小于评估阈值 0.10 m。整集 **460 步，成功，SPL 0.104431，路长 69.725 m**。末段控制不读取目标真值。前段使用了实际导航中不可得的 navmesh 引导和额外环视，末段冻结目标并省略重新检测。该结果只确证这条路线可以接上原局部控制成功。
- 第 91 集另从首见 t431 和首个保留框 t433 分别执行特权停车实验，以 #202 的合法视点指导原生动作，在真实剩余预算内搜索可停车位姿。两分支均于第 453 个动作完成 STOP，最终合法视点距离 0.0224 m，SPL 0.105012。此项隔离局部控制对成本的影响。
- 第 50 集 t497 首见，只剩 3 个动作，最近合法视点仍有 4.384 m。分叉位置之后最多两次 0.25 m 前进再 STOP，不能进入 0.10 m 合法范围。结论限于这条路线的首见时机，更换更早决策点或提前选择观测朝向仍可能改变结果。

## 复现和文件

服务器研究根目录为 `/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research`，下列命令的工作目录为其 `experiments`。案例程序在专用工作树固定提交运行。输出路径须为新名。

```bash
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
P=/home/zyq/miniconda3/envs/vlfm/bin/python
CODE="$R/experiments/room_route_local_code_8d1bd0c"
cd "$R/experiments"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg
CUDA_VISIBLE_DEVICES=0 "$P" "$CODE/room_route_oracle.py" "$R" "$PWD/new_routes"
CUDA_VISIBLE_DEVICES=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$P" "$CODE/route_detection.py" "$R" "$PWD/new_routes" "$PWD/new_det"
CUDA_VISIBLE_DEVICES=0 "$P" "$CODE/route_goal_oracle.py" "$R" "$PWD/new_routes" "$PWD/new_det/detections/detections.jsonl" "$PWD/new_goal"
"$P" "$CODE/route_candidate.py" "$R" "$PWD/new_goal/p53SfW6mjZe_91_433.npz" "$PWD/new_candidate"
"$P" "$CODE/route_candidate.py" "$R" "$PWD/new_goal/p53SfW6mjZe_91_433.npz" "$PWD/new_candidate" --qwen-port 16662
CUDA_VISIBLE_DEVICES=0 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$P" "$CODE/route_local_control.py" "$R" "$PWD/new_routes/p53SfW6mjZe_91.json" "$PWD/new_candidate" "$PWD/new_goal/p53SfW6mjZe_91_433.npz" "$PWD/new_local.json"
```

服务依赖为历史 DINO 14181、YOLO 16684、MobileSAM 16683，以及使用部署 9B 权重和原提示的 Qwen。上列端口是本次运行配置，独立 Qwen 服务通常随实验结束关闭。首次尝试以贪心跟随器导航至单一真值视点时发生 `GreedyFollowerError`，原日志 `room_route_goal_01.log` 保留。第二次使用合法原生离散动作搜索，输出记录了搜索节点、动作及位姿。第 50 集在根节点就因最短路长度与剩余动作上界不相容而排除。

|服务器 experiments 下的证据|内容|
|---|---|
|`room_route_oracle_01/p53SfW6mjZe_{50,91}.json`|逐帧路线、原始帧哈希、根帧配准、可达代价、合法像素和门口语义。原图相对路径、配置哈希、策略和权重来源均随记录保存|
|`room_route_oracle_01/route_frames/`、`positive_frames/`、`*_arrival.jpg`|沿路关键视图、5 张完整阳性 RGB、原选和备选处 12 朝向环视|
|`room_route_detection_01/detections/{detections.jsonl,meta.json}`|五帧两级检测、框与权重哈希|
|`room_route_goal_02/{goals.json,p53SfW6mjZe_91_433.npz}`|真值靠近动作链、t433 对齐的 RGB/深度/语义和位姿|
|`room_route_candidate_01/{candidate.json,verification.json,annotated.png}`|SAM、Qwen、深度点云、目标像素回投和原复核整帧|
|`room_route_local_01.json`|真实部署 PointNav 与近距停车每一步的距离、动作、计数和末端指标|

补充实验实际使用 `CUDA_VISIBLE_DEVICES=0 "$P" "$R/experiments/room_route_early_code_33ce49c/route_early_views.py" "$R" room_route_oracle_01 room_route_early_01`。`room_route_early_01/views.json` 保存全部 24 个方向和图像哈希，两个 `*_sweep.jpg` 供独立核对。

早期历史姿态审查另用 `CUDA_VISIBLE_DEVICES=0 "$P" "$R/experiments/room_route_histcode_67748b7/route_early_views.py" "$R" room_route_oracle_01 room_route_histview_01 --original-roots`。`room_route_histview_01/views.json` 保存配准、历史位置、可通行距离、逐方向像素与哈希，目录中的两幅 `*_sweep.jpg` 是从真实 t104/t233 起始的观测。

探针源码入口为 [三臂路线实验](room_route_oracle.py)、[二级检测](route_detection.py)、[合法视点 Oracle](route_goal_oracle.py)、[候选复核和点云](route_candidate.py)、[原版局部控制](route_local_control.py)。采集的图像、权重和高维数组保留在服务器，不提交到代码仓库。
