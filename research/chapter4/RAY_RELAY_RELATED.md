# 量程受限的目标观测与已有方法

本对照聚焦两个具体问题。源掩膜可见而深度饱和时，如何保留目标距离的不确定性？这种不确定性是否大到值得采取新的导航动作？以下按原作方法及本实验实际验证的变量进行比较，检索于 2026 年 12 月 12 日。

| 工作 | 原方法的状态与决策 | 对此项研究的约束 |
|---|---|---|
| Javier Civera、Andrew J. Davison、J. M. M. Montiel，*Inverse Depth Parametrization for Monocular SLAM*，IEEE T-RO，2008 | 无度量深度的单目点特征锚定于首次观测相机，用方位和逆深度表示。相机移动带来的视差通过 EKF 改进地图及定位估计。见第 III、IV 节。 | 用射线及逆深度保留远点不确定性已有明确先例。本文使用的 $5/Z^2$ 是人为设定的右删失工作分布；其数值形式并非来自该论文的拟合。 [作者全文](https://webdiis.unizar.es/~jcivera/papers/civera_etal_tro08.pdf) |
| Arash Asgharivaskasi、Nikolay Atanasov，*Semantic OcTree Mapping and Shannon Mutual Information Computation for Robot Exploration*，IEEE T-RO，2023 | 多类别占据图采用逐射线距离与类别观测。其前向模型沿射线累乘沿途空闲概率和命中类别概率，公式 3 用预期地图互信息与轨迹成本之比选择可执行轨迹。见第 IV–VI 节。 | 三维语义信念、预测未来射线观测、按收益和成本选择运动这一组合已有前例。这里直接测量的变量是当前目标候选在短运动后可获得的同实例可靠表面，尚未证实其能改善完整导航。 [作者全文](https://erl.ucsd.edu/ref/Asgharivaskasi_ActiveMulticlassMapping_TRO23.pdf) |
| Jingsen Zhu、Silvia Sellán、Alexander Terenin，*A Bayesian Approach for Task-Specific Next-Best-View Selection with Uncertain Geometry*，SIGGRAPH，2026 | 对条件几何分布采样可能的表面，从每个候选相机模拟扫描，然后比较任务效用相对于当前观测的正向改善，公式 5、6 给出选择准则。第 3.2 节区分点云分类、分割及表面覆盖。 | 按下游任务价值选视角的基本原理已经发表。我们的小实验只对已可见掩膜中的饱和射线建模，通过原生相机及短动作检验预测；没有估计物体完整表面，也没有复现原文分类器权重。 [论文第 3 节](https://arxiv.org/html/2605.05095v1#S3) |

三者与本研究共享的内容包括可更新的空间不确定性、对未来观测的预测以及行动成本。把饱和值从精确点还原为深度下界，首先是传感器协议正确性要求。训练数据目前支持一个范围更小的命题：从后续普通 RGB-D 反投影，能够部分校准先前饱和射线再次落入可靠量程的概率。要成为第四章的独立方法贡献，还需说明它是否改变正确的行动选择、是否保持原有成功，以及原始检测阈值、遮挡与实例误关联为何不能由简单多走几步解决。有关 MOCNav、RefBeliefMap、STRIVE 等确认机制的完整创新性判断仍须结合主报告及独立配对测试。
