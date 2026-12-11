# 量程受限的目标观测与已有方法

本对照聚焦两个具体问题。源掩膜可见而深度饱和时，如何保留目标距离的不确定性？这种不确定性是否大到值得采取新的导航动作？以下按原作方法及本实验实际验证的变量进行比较，检索于 2026 年 12 月 12 日。

| 工作 | 原方法的状态与决策 | 对此项研究的约束 |
|---|---|---|
| Javier Civera、Andrew J. Davison、J. M. M. Montiel，*Inverse Depth Parametrization for Monocular SLAM*，IEEE T-RO，2008 | 无度量深度的单目点特征锚定于首次观测相机，用方位和逆深度表示。相机移动带来的视差通过 EKF 改进地图及定位估计。见第 III、IV 节。 | 用射线及逆深度保留远点不确定性已有明确先例。本文使用的 $5/Z^2$ 是人为设定的右删失工作分布；其数值形式并非来自该论文的拟合。 [作者全文](https://webdiis.unizar.es/~jcivera/papers/civera_etal_tro08.pdf) |
| Arash Asgharivaskasi、Nikolay Atanasov，*Semantic OcTree Mapping and Shannon Mutual Information Computation for Robot Exploration*，IEEE T-RO，2023 | 多类别占据图采用逐射线距离与类别观测。其前向模型沿射线累乘沿途空闲概率和命中类别概率，公式 3 用预期地图互信息与轨迹成本之比选择可执行轨迹。见第 IV–VI 节。 | 三维语义信念、预测未来射线观测、按收益和成本选择运动这一组合已有前例。这里直接测量的变量是当前目标候选在短运动后可获得的同实例可靠表面，尚未证实其能改善完整导航。 [作者全文](https://erl.ucsd.edu/ref/Asgharivaskasi_ActiveMulticlassMapping_TRO23.pdf) |
| Jingsen Zhu、Silvia Sellán、Alexander Terenin，*A Bayesian Approach for Task-Specific Next-Best-View Selection with Uncertain Geometry*，SIGGRAPH，2026 | 对条件几何分布采样可能的表面，从每个候选相机模拟扫描，然后比较任务效用相对于当前观测的正向改善，公式 5、6 给出选择准则。第 3.2 节区分点云分类、分割及表面覆盖。 | 按下游任务价值选视角的基本原理已经发表。我们的小实验只对已可见掩膜中的饱和射线建模，通过原生相机及短动作检验预测；没有估计物体完整表面，也没有复现原文分类器权重。 [论文第 3 节](https://arxiv.org/html/2605.05095v1#S3) |

**RefBeliefNav。** Jingzhi Huang 等，*Have You Seen It Clearly? Uncertainty-Guided Belief Refinement for Zero-Shot Object Navigation*，arXiv v1，2026-10-11。第 3.4 节式 7–10 先检查高价值局部证据是否欠支持，或排名靠前的局部候选是否分差小且不确定。空间支持不足时，在有限可达相机位置及朝向中，依距离上下限、水平视野、已知自由空间射线判断能否共同观察证据点，在运动成本上限内最大化不确定性加权可见证据。空间支持充足而语义含糊时，在原位做图像推理。第 3.5 节进一步把前沿和历史站位放在同一搜索池中。将主动观测与代价感知的前沿选择相结合已有直接先例。 [原文第 3.4 节](https://arxiv.org/html/2610.15375v1#S3.SS4)

**MOCNav。** Jianfei Yang 等，*MOCNav: Direction-Aware Evidence Competition over Multi-view Object-Centric Memory for Object-Goal Navigation*，arXiv v1，2026-12-08。第 3.3 节以物体锚点到相机位置的方位划分 12 个初始扇区，相邻扇区可合并；同一位置原地转动不会改变这个方位。式 3–5 使用 0.1 米表面体素并集、检测与可见漏检的加权类别证据、可能可达的扇区数。距离并未被忽略，漏检负证要求在 5 米内且无遮挡、深度相容，扇区能见性候选又受实例轮廓外 0.6–4.2 米限制。第 3.4 节通过目标与最强混淆类别的证据差决定保留或可逆否决，停止仍取决于导航规则。其扇区不是传感器光轴角度；同站左右旋转可以拍到可辨性很不相同的图像。 [原文第 3.3 节](https://arxiv.org/html/2612.12386v1#S3.SS3)

**STRIVE。** Haokun Zhu、Zongtai Li 等，*STRIVE: Structured Representation Integrating VLM Reasoning for Efficient Object Navigation*，ICRA 2026。附录 F-B 将取景与复核区分为两个步骤。在当前到目标的路径上按约 0.25 米间隔取点，倒序检查朝向目标时的投影：物体已有点云入镜比例超过 95%，投影框面积大于源框面积，宽度及高度分别大于原宽、高乘以面积比平方根再乘以 0.8。选择首个满足点，然后使用 VLM 做一次重审。公开提交的筛选段用投影位于图像边界内的点数计算其所谓可见比例；该比例没有据当地当前真实深度逐像素验证遮挡。不能用“机位是几何算出来的”作为与 STRIVE 的技术区别。 [附录 F-B](https://arxiv.org/html/2505.06729v2) [官方方法代码](https://github.com/igzat1no/STRIVE/blob/1872d73b7db297705d251df73bf5f08ffed0d749/objnav_agent_with_process_obs.py#L1231)

### 在共同可记录动作上的 STRIVE 取景准则对照

固定上述三个取景准则，以 BeliefMapNav 首个弱框的 SAM 掩膜和原生归一化深度生成单帧点云，排除未测或饱和像素。沿当前朝向最多前进一米，每 0.25 米测试一次，并排除超出物体中心平面和有实测碰撞障碍的候选。倒序比较四个距离，在连续朝向处评估取景，再映射到实际 30° 动作；若无满足候选或没有直接点云，保留原位。另以离散后的实际朝向直接判门槛作灵敏度检查。这个有限路径对照未调用 STRIVE 的导航上下文、原生对象历史、完整 PathFinder 曲线、检测器或房间推理。

| 已有弱源 | 无直接测量点云 | 取景判据触发移动 | 已执行完全相同命令 | 相对原位新增强框且仍是同一合法实例 | 一律前进一步得到的强同实例数／完整弱源数 |
|---|---:|---:|---:|---:|---:|
| fit288，85 | 19 | 13 | 80 | 0 | 2／85 |
| 407，130 | 22 | 17 | 124 | 1 | 2／130 |
| dev60，17 | 6 | 2 | 16 | 0 | 0／17 |

407 队列 `xgLmjqzoAzF[17665]` 的弱椅子框原分数 .583，一步原向靠近仍为弱框；判据选择前进四步，真实末端同一合法椅子的首框分数达 .846，且既有原 Qwen 复核肯定。原位未选中已执行候选时继续保存缺失；例子说明现有几何取景准则本身可以获得一个更利于确认的观察。算法需同时比较几何取景、原位和简单靠近，并验证原有成功的保持。新 180 源动作另外封存，49 个弱源中 4 个触发移动，8 个没有直接点云。固定代码为 `strive_corridor_control.py`，提交 `1e67cd7`；服务器目录 `strive_{archive,new180}_{lock,result}_1e67cd7/` 分开保存。

这些研究已经覆盖可更新的空间不确定性、对未来观测的预测、不同角度的证据去重以及行动成本。把饱和值从精确点还原为深度下界，首先是传感器协议正确性要求。已有实验支持一个范围更小的命题：从后续普通 RGB-D 反投影，可以部分校准先前饱和射线再次落入可靠量程的概率。转向对照还发现，同一真实椅子可靠复测的旧表面更多时，可能失去原生目标框。要形成第四章的独立方法贡献，还需要能够预报并改变正确的行动选择、避免原成功退化，并以独立导航终局支持这一机制。
