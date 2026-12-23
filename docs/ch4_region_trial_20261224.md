# HM3Dv1 单集复核记录

在 HM3Dv1 的 `DYehNKdT76V:47` 中，智能体要寻找马桶。卫生间入口附近有一面墙。旧策略先选离估计物体中心最近的临时空间分区，再对分区内的站点做可见性检查。t39 和 t157 分别只留下 2 个和 5 个位置。事后按规划器的观测位姿渲染，所有位置的马桶可见像素均为零，阻挡视线的是 313 号墙面。

本次只使用这一集做开发诊断。B、C、D 均已启用遮挡线索触发机制，B 是本次修改前的第二版。原始 BeliefMapNav、整套 2,000 集评估与本表分开。所有新轨迹均由正常策略从起点执行，未注入动作、目标位姿、语义真值或停止信号。



| 分支提交 | 开关 | GPU | 成功 | 步数 | SPL | 路径 m | 首次确认 |
|---|---|---:|---:|---:|---:|---:|---|
| B 44c2426 | 原第二版 | 3 | 1 | 176 | 0.232492 | 17.844 | t158 原生 |
| C d17da0f | --region-priority | 3 | 1 | 163 | 0.244400 | 16.975 | t146 原生 |
| D 573072b | --measured-pose | 1 | 1 | 51 | 0.819124 | 5.065 | t39 主动 |

## 归因

在相同原始输入下，C 将 t39、t157 的合格站点数从 0、0 提高到 4、15。新轨迹中第一次正式复看站的实拍 t58 和替代站 t72 都未通过左右边带检查。t80 因前进受阻终止该轮，第二次触发后由原生模块确认。仅放开临时分区不能保证得到高质量视角。

D 单独测试当前实测相机姿态。t39 保持水平时约 90.78% 的实例点得到深度支持，而原取景器选择下俯 30° 之后的侧边射线含有未知空间。D 允许通过地图和现场双重检查的当前姿态参与比较，t39 计划 A、B 两站，A 为当前位置。t10 与 t39 的空间关联通过，Qwen 只接收 t39 并确认马桶。取消 B 站后 t43 原生复核也给出肯定结果，t50 安全停靠并执行 STOP。共享点云支持 32/313，略高于 10% 门限。D 同时修正角区边界和链式合并。仅应用这两处保护时，冻结 t39、t157 的计划与 C 相同。D 未放松遮挡标准，原始 t157 的实测画面仍被拒绝。

B/C/D 事后回放的 RGB、深度全部与原始输入匹配。B 与 C 之间从 t41 起动作不同，C 与 D 从 t40 起动作不同。除 GPU 号外，任务、出生位姿、权重与评估参数核验一致。这是开发案例，不能作为独立测试或估算全量 SR 增益。临时分区偏好一步，路径长度和偏差以米计，除以上下两组的最低支持比例。代价尺度未经独立校准。

## 复现

在对应独立固定提交的工作树执行，使用全新的输出目录。命令和运行摘要在各组 trial.json、run/active/events.jsonl、run/executed.json、post/audit.json 和 exit.json 中。基线代码及常规评测入口保持原行为。

```bash
R=/home/zyq/AV-Nav/runs
PY=/home/zyq/miniconda3/envs/vlfm/bin/python
SPEC=$R/ch4_canonical_2000_20261212/specs/0562.json
# C, d17da0f
"$PY" -Bu scripts/ch4_occlusion_trial.py "$FRESH_C" --spec "$SPEC" --gpu 3 --region-priority
# D, 573072b
"$PY" -Bu scripts/ch4_occlusion_trial.py "$FRESH_D" --spec "$SPEC" --gpu 1 --measured-pose
```

实验输出在 `/home/zyq/AV-Nav/runs/ch4_occlusion_from_reset_20261224_{b,c,d}`。对照脚本 `scripts/ch4_region_pair.py`，输出位于 `/home/zyq/AV-Nav/runs/ch4_region_compare_20261224/{B_C,B_D,C_D}.json`。B 的 t39、t157 相同输入分析见相邻的 check_39、check_157、measured_39、measured_157 目录，各有 comparison.json。规格哈希 `1a419ab9011e6c78a272095760630b7ad5f14bc1cf90b8f8c8c0130fa1af9303`。数据分片哈希 `5104f7651a5840a3cda1fad26c6902ec8cc69c6dc1f757de833edb5c8aa68a15`。仅使用本机服务，无付费 API。

下一步宜在独立场景中同时测量正确确认、误接受、成功退化及移动成本，分离分区偏好与当前视点参与的效应。
