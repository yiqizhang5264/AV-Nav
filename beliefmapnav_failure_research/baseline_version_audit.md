# 源码与运行基线可比性

**这批数据支持评价实际部署的混合版本基线。** 两套运行使用相同的导航任务配置，目标复核解析器有三段历史。比较新算法时，应保留这批原始记录，再在同一冻结版本下作配对 A/A、A/B。三段对应不同场景与 split，段间 SR 差不能估计解析器的作用。

| 版本证据 | Episode | 策略文件 SHA-256 | 历史证据等级 |
|---|---:|---|---|
| 早期，解析修补前 | 9 | `46b91989a08ad81f91d60759dde3a3ce5b45ca2755ad734cef546df0ff9738b5` | 推定。早期 manifest 记录 AV-Nav `542abd9`；修补前备份与原始服务器归档内的策略文件逐字节一致。运行当时未单独记录策略哈希。 |
| 第一版 | 101 | `26be5f865f16cf797a6b1049daf3d4c7fe030ec7d7d224da39fb123691db9112` | 对应套件直接记录，现存基础目录一致 |
| 第二版 | 1890 | `c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d` | 对应套件直接记录，修复目录与部署提交 `fa7d56b` 一致 |

## 发布、归档、部署和本地副本

发布 Git 提交为 `c9800d09c2e0f0203a0efbee976d421afade7456`。本地缓存 clone 的工作树有三处变更，涉及 `slam.py`、`itm_policy.py`、`openai_api.py`。论文对照直接读取该提交的 Git 对象。本地源码归档 SHA-256 为 `bcdfa3281340288d660acaadb5c79cd8f0e029ba6aaccf28874c4f8cb0b4fc22`，与服务器来源标记一致。归档中存在 CRLF，审查同时检查原始字节、换行归一和 Python 模块 AST。具体输入和结论逐文件列在 `upstream_reference.json` 及 `evidence/source_audit_v2.json`。

两个服务器目录各核对 77 个项目源码／配置文件，无缺失；两目录间只有 `vlfm/policy/base_objectnav_policy.py` 文件字节不同。每个部署目录相对发布提交均有 9 个实质或适配文件偏差，即下表所列。其余 68 个文件在原字节或换行归一后与发布对象一致。这里的范围不包括所有第三方包、权重和视频。

| 相对路径或文件 | 经核对的行为差异 | 对归因的意义 |
|---|---|---|
| `scripts/launch_multi_eval.sh` | 分片范围修复 | 本次实际以 worker 按范围启动，覆盖率另用数据集核验 |
| `openfusion/slam.py`、`openfusion/state.py` | SAM2 路径适配、补充时间模块导入 | 部署与依赖兼容 |
| `policy/habitat_policies.py` | 初始化由 13 次左转改为 12 次 | 会改变初始朝向及剩余预算 |
| `policy/itm_policy.py`、`vlm/openai_api.py` | 模型及端点配置、Qwen 无 thinking、未知类别属性结构等适配 | 感知／语言服务与论文的 GPT-4o 组合有差异 |
| `utils/habitat_visualizer.py`、`vlm/server_wrapper.py` | 绘图边界过滤、HTTP 等待时间 | 影响渲染健壮性与服务行为 |
| `policy/base_objectnav_policy.py` | v1 支持独立 yes/no 末行；v2 支持行内显式答案、多个显式答案取末个、不可解析时作 no | 会改变目标确认或是否完成一集。用历史 `ca97a0e` 补丁重建 v1，再用增量补丁重建 v2，两版均与对应服务器模块 AST 匹配。 |

## 实际配置、软件及模型

从 12 个有结果的 attempt 的 `stderr.log` 分别截取配置 YAML，对全部叶子键逐值比对。唯二差异为 `habitat_baselines.test_episode_count` 和 `habitat_baselines.video_dir`。共同配置包括 `HabitatITMPolicyV2`、VQA 启用、seed 100、iterator shuffle 关闭、预算 500、前进 0.25 m、转向 30°、RGB 640×480、COCO／非 COCO 阈值 0.8／0.4、PointNav stop radius 0.85 m。Habitat 距离目标是合法 VIEW_POINTS，成功距离阈值 0.1 m。配置种子无法单独证明各第三方随机数、GPU 内核及服务逐步可重放。

所有有效 attempt 的 provenance 都记录同一导航解释器 `/home/zyq/venvs/beliefmapnav-c9800d0/bin/python`、同一 Qwen3.5-9B 模型名、GPU DINO 14181、BLIP2 14182、SAM 14183、YOLO 14184 及关闭 Habitat 录像。worker 脚本和历史参数见 AV-Nav 的 `scripts/run_beliefmapnav_full_worker.sh`、各 attempt 的 `provenance.txt` 和 `stderr.log`。本次读取该解释器环境得到 Python 3.9.23、Habitat-Lab／Sim 0.2.5、torch 2.6.0+cu124、NumPy 1.26.4、CuPy 13.4.1、Open3D 0.19.0。**这些包版本是本次读取时的环境**；历史 manifest 与实时 freeze 的证据分开保留。

早期和 v2 套件记录 Qwen snapshot `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。三个 v1 套件的 Qwen snapshot、dataset SHA 和部分提交字段原样为 `unknown`。共用模型名、端口和服务器轨迹支持运行可比性，但不能补成历史权重指纹。逐文件重新散列了两个部署根目录的 7 项导航资源，包括 DINO、MobileSAM、YOLO、RedNet、SAM2、PointNav 和 dummy policy，对应哈希全部相同。服务在每次历史请求中实际加载的权重、服务侧完整随机种子和原始 API 状态仍缺逐请求证据。

v2 的不可解析回退提示在 14 个已完成 Episode 出现 14 次，其中 5 个失败、9 个成功。对旧版本不能用该提示的缺失估计解析异常率。针对这 14 集，可离线复核原响应与控制流，随后按相同随机条件检验是否改变导航结局。直接把 5 个失败记作解析器所致会高估证据。
