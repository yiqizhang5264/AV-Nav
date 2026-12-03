# 近目标 STOP 的终态几何审查

2026-12-03。在两个已定位的近距 STOP 分支各取旧日志标签 `false_positive`、`bad_stop_true_positive` 两层，每层按预先固定的 SHA-256 顺序取 2 个失败，共 8 集。7 集匹配到同场景、同目标、同停止分支、同 attempt 的 7 个不同成功。`TEEsavR23oF:62` 没有此类成功。匹配选择优先同 attempt，其次初始测地距离差最小。最大差 8.487 m。四格失败总体为 227、7、80、5，大幅不平衡，此小样本用于区分机制，不能直接估计 319 集中的机制比例。[选样、复演与数据核验脚本](../scripts/audit_terminal_goal_geometry.py)

## 方法

对 15 集在实际配置下按原动作运行零传感器、零渲染的 Habitat-Sim CPU 重放。逐集检查动作 SHA-256、完整测地序列、终局目标距离及 STOP 前后身体位置。15 条测地序列与此前全量原生重放逐步最大差均为 0 m。每集最后一次 `navigate` 动作前，从两条相邻日志读取策略查询目标的距离 `cur_dis_to_goal` 与方位 `origin theta`。坐标基准为 Habitat 世界水平面 (X,Z)。真值集合取本集目标类别、带合法视点的全部标注实例。样本中每个此类实例都有标注中心。

令 p 为身体水平位置、g 为当步内部目标，日志给出 ρ = ‖g − p‖。对任一组标注点 S，令 dᵢ 为身体到第 i 个点的水平距离。三角不等式给出的下界为 minᵢ |dᵢ − ρ|，上界为 minᵢ dᵢ + ρ。内部目标到最近标注点的水平距离落在这个区间内。分别对同类实例中心和合法视点的水平投影计算。这两个界限都独立于方位。标注中心到内部目标的距离也受物体尺寸、表面位置影响。

另从原生终态身体四元数取得水平朝向 ψ，将日志方位 θ 写成身体坐标系的前向和左向分量。世界水平前向为 (−sin ψ, −cos ψ)，左向为 (−cos ψ, sin ψ)，据此还原 g。Habitat 0.2.5 的三维 GPS 在初始身体坐标系内，Compass 返回相对初始航向。部署策略使用 (−GPS_z, −GPS_x)，rho_theta 再旋转到当前身体坐标。正前、正左、正右、左转 90° 后朝前／朝左及 31 个方位的三角界限均通过本地测试。[GPS 与 Compass](https://github.com/facebookresearch/habitat-lab/blob/17ec6b3c1d6e0f71d2834e62b52a308b567ad843/habitat-lab/habitat/tasks/nav/nav.py#L355-L454) · [策略坐标](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/policy/habitat_policies.py#L232-L250) · [相对方位](https://github.com/ZiboKNOW/BeliefMapNav/blob/c9800d09c2e0f0203a0efbee976d421afade7456/vlfm/utils/geometry_utils.py#L9-L43) · [坐标与界限测试](../tests/test_terminal_goal_geometry.py)

## 原失败终步的三种情形

下表单位为米。最后一列表示“水平离内部目标最近的合法视点”的站立高度减去机体站立高度。该视点的所属实例也可能与水平最近中心不同。协议采用机器人到一组合法视点的测地距离，成功阈值严格小于 0.1 m。

| Episode | 停止规则 | 旧标签 | 内部目标距机体 | 内部目标到最近标注中心的方向无关下界 | 还原后到最近中心的水平距离 | 机体到合法视点的测地距离 | 最近视点高差 |
|---|---|---|---:|---:|---:|---:|---:|
| zt1RVoi7PcG:111 | ≤0.6 m | FP | 0.597 | 3.238 | 3.504 | 9.141 | −3.000 |
| 6s7QHgap2fW:35 | ≤0.6 m | FP | 0.574 | 0.020 | 1.128 | 6.206 | +2.800 |
| bxsVRursffK:16 | ≤0.6 m | bad stop TP | 0.425 | 0.084 | 0.183 | 3.905 | −3.000 |
| wcojb4TFT35:16 | ≤0.6 m | bad stop TP | 0.371 | 0.265 | 0.272 | 0.222 | 0.000 |
| XB4GS9ShBRE:91 | 变化 <0.1 m | FP | 0.621 | 0.211 | 0.461 | 2.230 | −2.600 |
| TEEsavR23oF:62 | 变化 <0.1 m | FP | 0.818 | 6.598 | 8.233 | 22.157 | +3.000 |
| wcojb4TFT35:22 | 变化 <0.1 m | bad stop TP | 0.884 | 0.237 | 0.275 | 0.159 | 0.000 |
| 6s7QHgap2fW:96 | 变化 <0.1 m | bad stop TP | 0.985 | 0.406 | 0.406 | 0.148 | 0.000 |

**目标点在水平面就偏离全部标注中心。** `TEEsavR23oF:62` 寻找 plant，即使忽略方位，所有同类中心离策略停止所依据的点至少 6.598 m，所有合法视点的水平投影至少 5.445 m，所有合法视点高度与机体至少差 3.000 m。`zt1RVoi7PcG:111` 寻找 tv_monitor，对中心和视点的同类界限分别为 3.238 m 和 2.462 m。该集成功对照 `:31` 的推回坐标距最近中心仅 0.104 m，机体到合法视点 0.006 m。前两集应优先核查生成目标的框、掩膜、深度和点云来源。末帧进入直接停车分支已有日志证据，具体错误实例或投影环节仍未定位。

**水平对齐可与楼层分隔共存。** `bxsVRursffK:16` 的终步机体 y 为 +0.025 m，策略目标投影离 toilet 446 的标注中心 0.183 m。离该投影水平最近的合法视点也属于 446，站立高度约 −2.975 m。全类别另有与机器人同高的视点。成功对照 `:84` 的终步机体也在 +0.025 m，最近中心为 219，间距 0.407 m，最近合法视点与机体同高。仅按水平最近视点判断实例／楼层也会出错，例如成功的 `XB4GS9ShBRE:25` 到合法视点测地距离 0.060 m，但水平离内部目标最近的合法视点却低 5.600 m。本次数据支持测量“XY 接近但三维任务未完成”，终点点云是否真的延续了早先对 446 的观测仍缺逐点来源记录。

逐项查询该场景的原始数据集，446 的 **60 个**合法视点全部为 y = −2.97532 m，219 的 **73 个**全部为 +0.02468 m，27 的 **136 个**为 +0.02468 至 +0.32108 m。ep16 从 y = −2.97532 m 出发，末次 STOP 时已升高 3.000 m。早期窗口的语义真值曾出现 446，终步内部目标与同一低层实例的水平中心贴近，这为检查跨楼层目标缓存提供了具体时间、实例和位置。ep84 自 +0.02468 m 出发，在同高层成功。是否把 446 的历史点一直带到高层，取决于两段之间的云来源、清理及替换记录。[原始语义窗口](replay_validation.md) · [逐实例高度复核脚本](../scripts/check_terminal_instance_views.py)

**同层近目标、协议边界两侧。** `wcojb4TFT35:22`（失败）和 `:76`（成功）均走距离变化分支。还原点距最近同类中心 0.275 和 0.267 m，同类视点测地距离 0.159 和 0.079 m。`6s7QHgap2fW:96`（失败）与 `:82`（成功）寻找同场景唯一标注 toilet，在该分支分别于 0.148 和 0.098 m 处 STOP。此类样本应查直接 STOP 前的视点可达性、局部动作及再前进一步的后果。对前述远离中心的两个病例，处理停止时机仍需一并解释当时的目标定位。改变哪一项能恢复、是否损害原成功，均须由配对干预测量。

## 复查

服务器研究目录下的 `diagnostics/stage_c_terminal_geometry_01/terminal_geometry.json` 保存每一对的入选层和母数、原始日志绝对路径／LF、身体三维坐标、推回的内部水平目标、标注及视点集合的界限、数据与脚本指纹。同目录 `diagnostics/stage_c_terminal_geometry_01/instance_heights.json` 保存对这 15 集逐实例复核的视点数量、相对机体的所有视点高度上下界、最小绝对高度差和水平距离。

首次运行使用历史入口 `/home/zyq/venvs/beliefmapnav-c9800d0/bin/python`。随后用项目指定的 `/home/zyq/miniconda3/envs/vlfm/bin/python` 从同一组原动作重新核验全部 15 集，以 `diagnostics/stage_c_terminal_geometry_02` 为独立输出。两个入口的 prefix 不同，实际可执行文件都解析为 vlfm 的 python3.9，Python 3.9.23、NumPy 1.26.4 及其加载路径、Habitat-Sim 0.2.5 的 egg 及其加载路径完全一致。两次的 `terminal_geometry.json` 逐字节一致（SHA-256 `412bbc153447c903b4c8d880f39830273d0d8d39d74b0db484c98584dbec4a41`），`instance_heights.json` 也逐字节一致（`53a089ca5166490a3f413f5a45392c74e18ba654d2a64cbc39b506d2eabb2e95`）。运行时与文件对照存于 `diagnostics/stage_c_terminal_geometry_02/runtime_comparison.json`。项目指定解释器的复核命令如下。再次运行需另取新目录。

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  PYTHONPATH=/home/zyq/venvs/beliefmapnav-c9800d0/lib/python3.9/site-packages/habitat_sim-0.2.5-py3.9-linux-x86_64.egg \
  /home/zyq/miniconda3/envs/vlfm/bin/python scripts/audit_terminal_goal_geometry.py \
  data/episode_master_index.csv diagnostics/stage_c_terminal_01/terminal_evidence.csv \
  diagnostics/full_opportunities_01/episodes.jsonl diagnostics/stage_c_terminal_geometry_02
/home/zyq/miniconda3/envs/vlfm/bin/python scripts/check_terminal_instance_views.py diagnostics/stage_c_terminal_geometry_02/terminal_geometry.json \
  data/episode_master_index.csv diagnostics/stage_c_terminal_geometry_02/instance_heights.json
```
