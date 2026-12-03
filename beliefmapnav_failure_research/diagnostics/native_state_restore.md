# 第 143 步的原生运动状态能否恢复？

以 `bxsVRursffK:83` 新对照首个合格门控发生前为切点，使用该集冻结的 Habitat-Sim 0.2.5、场景导航网格、起点和 269 个合法视点，在 CPU 上按原始动作先走到第 143 步。从同一运行保留一份未中断参考，再将身体位置、四元数、局部变换矩阵、合法视点、上次距离查询的位置和结果写入一个 4,900 字节的检查点。两个恢复试验各使用两个新建的原生模拟器。各自从磁盘读检查点，依次接受真实对照余下的 327 个动作，逐个比较起始及后继的 328 个身体状态、328 次测地距离和 327 个动作对应的碰撞结果。零传感器配置只对行走与左右转执行身体运动，俯仰和 STOP 保持身体位置及朝向。

|恢复入口|和未中断参考逐位相同的位置|朝向|测地距离|碰撞|两个新副本彼此|
|---|---:|---:|---:|---:|---|
|`Agent.set_state`，使用保存的位置与 xyzw 四元数|328/328|328/328|328/328|327/327|全部相同|
|向场景节点赋保存的 4×4 身体变换矩阵|39/328|0/328|63/328|327/327|全部相同|

两种写法都产生可重复的恢复副本。但直接写矩阵在恢复当步就与参考四元数产生浮点差异，位置和测地距离在执行 6 个动作后也出现差异。全后缀最大位置误差为 0.1053 毫米，最大测地距离误差为 0.1049 毫米。327 步中原生控制器返回碰撞 34 次。未中断参考与记录的身体 XY 最大相差 0.000000854 米，分支及终点到合法视点的测地距离分别为 0.0407488 和 5.7830205 米。

这个对照分开了“两个恢复副本一致”和“恢复回原状态后，与不打断的原程序一致”。在这一任务及动作序列上，公开的身体状态接口通过两项检验。结论仅覆盖给定动作下的静态导航网格运动和距离测量，策略选动作、深度图、俯仰传感器、任务计数与外部模型在该试验中没有被恢复。[可复现脚本](../scripts/verify_native_motion_restore.py)

服务器原始结果为 `diagnostics/native_motion_restore_01/motion.json`，SHA-256 为 `830fc82c4098684ed7e5287b675a8971de2216e978aa13fd97112ccd4ae5dfb4`。同目录的 `motion.npz` 是本次 CPU 重放所得状态，原始 GPU worker 当时只留指纹。复核时用新的输出目录运行。

```bash
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
P=/home/zyq/miniconda3/envs/vlfm/bin/python
A="$R/experiments/blacklist_closed_loop_20261203_01/arms/ep83_control"
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$P" "$R/scripts/verify_native_motion_restore.py" "$R" "$A" "$R/diagnostics/native_motion_restore_recheck"
```

## 疏体素语义图能否用原保存接口接续？

第 143 步的实测 `prefix.jsonl` 有 219 个分组，包含规划器、物体类云、SLAM 历史、活动体素、前沿判环历史和多个随机源。但是记录器对这些值只保存 SHA-256 摘要。原控制臂里有 40 份压缩掩码、逐步观察与拼图、模型文件和日志，未发现记录当时对象状态的 NPZ。模型文件是权重，掩码与已选坐标只能说明各步的部分输入输出。此前对 TSDF 和语义嵌入库进行的散列比较，可用于新录状态的完整性核验。

为判断部署版原生地图接口能否承担将来完整恢复，实测了冻结 `vlfm/mapping/openfusion/state.py` 的 `CFState` 类及其继承的 `save/load`。在原 Open3D 0.19.0 的 CPU 实例上构造两份单块小图。几何、内参和位姿相同，两份图的多尺度特征索引分别为 1 和 2，同一体素键的置信值分别为 1 和 2，特征向量、各尺度得分、引用计数及累计图像数也相应不同。调用原 `save` 后，两个 NPZ 都为 3,451 字节，12 个具名数组的类型、形状及内容全等，整个文件散列也完全相同。分别加载到两个新 `CFState` 后，几何块仍存在，语义索引、特征、引用计数、图像数全部为零，置信和尺度哈希表均没有该键。这是合成状态上的序列化功能检验；原导航在线更新中并未调用这次诊断的存盘流程。

`openfusion/slam.py` 第 54–60 行把整图保存委派给点状态。冻结的 `BaseState.save/load` 第 103–118 行处理 `world`、内参和位姿序列。与后续语义决策有关的字段包括 `CFState` 第 445–451 行建立的 `emb_keys`、`embedding_book`、`count`、`image_count` 和 `BaseState` 第 76–81 行建立的两个哈希表。第 1283 行起的 `get_uninspected_points` 以及第 1432 行起的 `compute_info_gain` 分别读取语义关联和置信信息。将原保存接口直接当作整个体素信念地图的检查点，会在两份不同的信念状态之间丧失区分力。[原生地图功能测试](../scripts/probe_semantic_checkpoint.py)

服务器 `diagnostics/semantic_checkpoint_01/mapper.json` 保存实验原值、恢复值、全部 12 个数组散列及原文件指纹，SHA-256 为 `63e5fd6d361592e5b1af4096d5a3ca0deaa7de9b0c75899a2f1c04bba6b4e869`。在上面的相同环境中可用新目录复核。

```bash
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$P" "$R/scripts/probe_semantic_checkpoint.py" "$A" "$R/diagnostics/semantic_checkpoint_recheck"
```

## 继续恢复策略状态的具体入口

- 从决策边界采集原值，同时保留已冻结的摘要。语义块应按世界坐标键保存及恢复，把 `emb_keys` 按新分配的槽位重新关联至正确世界块，保持特征库编号、引用计数、各尺度哈希、有效帧缓冲、相机历史以及当前楼层的障碍和前沿数据。不同恢复进程的底层哈希槽可能不同。
- 部署版 `planner/SA_inte.py` 第 321–325 行每次 `infer` 都从有序候选和收益构建距离矩阵并重置退火群体。需要恢复或重放这时真正消费的有序候选、分值、Python 随机流及第 213 行的 CuPy 接受采样。在分支前后分别核对求解器输出、返回的前沿和实际动作。
- 恢复后先与未中断原版对齐，再检查两个恢复分支彼此。把“已保存的局部状态片段足够重算一个决策”和“恢复整机后仍可独立继续探索”分开登记。后者还须处理 RGB-D 与各传感器局部变换、Habitat 任务计数及缓存、外部模型响应和随机状态。



## 已验证的语义补充存储

在隔离研究模块中实现 `save_sidecar` 和 `restore_sidecar`。对非空图，调用者用部署版接口保存基础体素、内参和历史位姿，并额外保存语义侧包。恢复时先加载基础图，侧包在校验基础图、内参、位姿、各字段类型和数组内容后才修改接收对象。空图可从同配置的原生空 `CFState` 恢复。状态采样点须位于积分完成且 RGB、深度和位姿队列均排空的决策边界。[补充序列化实现](../scripts/semantic_state_sidecar.py)

空间块按整数世界坐标绑定特征索引，独立保留置信表与尺度表自己的键集。特征库保存所有含非零位模式的行及各行原编号，包括没有块引用的特征、只有计数的行和含负零的行。原更新函数会检查整个特征库来分配空行，且在第 992 行对包含空闲槽位的整张 `emb_keys` 做 `torch.unique`。空闲槽存在非零编号时，当前实现拒绝打包，避免不同的槽位分配改变后续语义。积分次数、信息增益计算次数、观测高度和历史位姿的类型也纳入保存范围。

在 Open3D 0.19.0 中实测三个活动块，按坐标排序后的源槽为 `[1,2,0]`，在新分配的图中故意将相同三块移至 `[6,5,7]`。两个稀疏哈希表各有一个对方缺少的空间键，特征库保留 7 个稀疏行。加载后所有已序列化逻辑字段逐位一致。再向两边的原 `update_embedding_book` 输入两条相同的新特征，两边都分配了 `[1,2]`，更新后的逻辑地图仍逐位一致。一个空图恢复通过。四项负对照均获得预期拒绝，包括同空间键下 TSDF 被改、外层配置相同但 native 网格边长从 0.05 m 变为 0.10 m、侧包引用计数数组被改，以及空闲槽残存特征索引。[可复现实测](../scripts/verify_semantic_state_sidecar.py)

该三块受控样本使用的侧包为 3,327 字节。服务器结果 `diagnostics/semantic_sidecar_02/sidecar.json` 的 SHA-256 为 `7a37a1a50d93e5c1bb485232dbcb752465d680ad9b6e8588e36abf8fbb8b645e`，真实 Episode 的图容量、读写耗时与峰值内存仍待测量。此验证覆盖逻辑语义图和一次 CPU 原生特征分配，GPU 数值内核和哈希遍历顺序仍可能影响特征聚合、浮点排序或后续动作。SLAM 外层的相机历史、多楼层障碍地图、前沿退火状态、PointNav 与外部模型需要各自的状态恢复验证。

```bash
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$P" "$R/scripts/verify_semantic_state_sidecar.py" "$A" "$R/diagnostics/semantic_sidecar_recheck"
```

