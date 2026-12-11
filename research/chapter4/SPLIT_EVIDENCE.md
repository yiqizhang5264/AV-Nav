# 第四章输入注册与配对统计

## 数据边界

登记使用部署版 BeliefMapNav 引用的 HM3D ObjectNav v1 原始内容分片和场景资产。在服务器 `/home/zyq/AV-Nav/runs/ch4_20261211_split/` 保存机读证据。以下数字来自 CPU 数据核验。导航完成率和方法收益需由对应策略的自然终局产生。

| 来源 | 场景／集数 | 检查 |
| --- | --- | --- |
| 原始训练发布 | 80／3,971,566 | 与旧验证集 20 个物理扫描 ID 的交集为空。按固定哈希排序划为 48 个拟合、16 个开发、16 个封存场景。 |
| 历史发现集 | 20／2,000 | 逐行 JSON 哈希、原始类别、起点与姿态均与历史索引匹配。执行时记录策略文件哈希的两组为 101、1,890 集；另 9 集有推断值，原记录缺失。 |
| 首批拟合／开发 | 8／32；4／16 | 48 条均可在部署网格上放置起点，45 条到本类至少一个官方视点有有限最短路。45 条中的距离绝对差中位数为 0.147 m，8 条超过 0.5 m。 |
| 扩展拟合采集 | 48／288 | 每场景 6 集、每类 48 集。与首次拟合的源行和同类同起始姿态重复数均为零。284 个起点可行走，280 条到法定视点有有限路径。 |
| 独立封存集 | 16／192 | 每场景 12 集，六类各 32 集。三段源距离实际为 64／68／60。189 个起点在部署网格上可行走，180 条到法定视点有有限路径。192 条全部保留。 |
| HM3D v2 外部候选 | 16／446 | 官方 v2 验证集 36 个场景中 20 个与发现集重合。其余 16 个在部署目录中需映射原始资产路径前缀；16 个网格可加载，84 个场景与类别组合的目标实例 ID 与标签逐一匹配，438／446 个起点可行走。 |

100 个 v1 场景均存在纹理网格、navmesh、语义网格及语义标签。503 个场景与类别组合里有 12 个未通过逐实例语义名称核对。首次采集视图时只对通过的组合计算依赖像素真值的指标。全量方法评估保留登记分母。

## 身份、版本与存储

源分片内 `episode_id` 可以重复。读入统一以 `scene`、`row_index`、`row_sha256` 核验。行哈希使用 `hashlib.sha256(json.dumps(episode, sort_keys=True).encode()).hexdigest()`。发布清单还固定压缩分片哈希。旧策略文件的实测与推断字段分别存储在历史队列内。

| 文件 | 用途 |
| --- | --- |
| `manifest.json` | 原始发布、场景划分、首批采集、目标与文件审查。生成代码 `fdabacd`。 |
| `geometry_v2.json` | 首批拟合和开发队列的 Habitat 原生 PathFinder 核验、v1/v2 同扫描交集。生成代码 `1490c8d`。 |
| `cohorts_v1/{fit,development,heldout,historical_discovery}.jsonl` | 四份分别读取的冻结队列。范围及摘要哈希存于同目录的 `register.json`。生成代码 `95f0569`。 |
| `heldout_geometry_and_v2_assets.json` | 封存队列的几何核验与 v2 新扫描的资产核查。生成代码 `a4c0cf3`。 |
| `expanded_fit_v1/manifest.json`、`batch_01.json` 至 `batch_06.json`、`fit.jsonl` 和 `seal.json` | 六个互斥的扩展拟合批次，每批六类各 8 集。输入在运行策略前封存。几何在同级 `expanded_fit_geometry.json`。生成代码 `06bedc6`。 |

首次分配试图让每个封存场景各个距离层严格等量。实际源数据不能同时满足该约束和场景、类别配额。最终登记保留场景和类别的严格配额，近似距离分层，在任何策略输出产生前生效。

## 配对汇总入口

在固定代码工作区运行以下命令，输入为一个冻结队列、一个共同种子和两组逐集日志。输出文件必须是新路径。

```bash
python research/chapter4/paired_metrics.py --cohort heldout.jsonl \
  --results baseline.jsonl candidate.jsonl --baseline B0 --candidate AB \
  --seed 0 --draws 2000 --output paired.json
```

每条记录须有 `uid`、`scene`、`row_sha256`、`arm`、`seed`、`status`。自然终局填 `status=complete`，同时给出 `success`、`spl`、`action_count`。可附 `path_length_m`、`review_calls`、`runtime_s` 和 `trigger_count`。技术截断、异常、未启动条目单独列出。缺臂时仅给两臂已完成子集的描述值，完整队列的净 SR 保留为空。真实零触发进入触发率分母，未记录触发数的集次保留缺失。按物理场景整簇重抽，逐指标同时报告有效配对数。该入口接收第四章本次策略运行日志。

正式结果需要和同目录的 `register.json` 或 `seal.json` 核对输入队列的 SHA-256。另存摘要时可通过 `--seal` 显式指定。两臂终局齐全且匹配已封存注册时，输出才标记可用于主要比较。

## Additional fit-only near and far acquisition batch

The 48 previously frozen fit scans and the six target categories each receive at most one released start in the original near band (<5 m) and one in the original far band (≥10 m). Empty cells are reported. Exclude both earlier fit cohorts (32 and 288), episode hashes and identical camera pose/category, including quaternion antipodes. The independent seed `ch4-fit-near-far-20261212-v1` was frozen at `e363213` before reading any new view outcomes. All source and scene asset hashes were checked again. The 576 nominal cells yielded 407 registered rows, 234 near and 173 far. Of 169 missing cells, 104 had unavailable category or annotation mapping and 65 had no released episode in that distance band. Categories were bed 84, chair 70, plant 29, sofa 72, toilet 82, tv_monitor 70. Eight batches contain 47/54/55/45/55/51/53/47. No cells were filled from another category or distance band. Manifest SHA-256 `d1ee222377e7aa427b28a6090810d0c8fa3fab3111d43655cd526177a9188b59`, directory `/home/zyq/AV-Nav/runs/ch4_20261211_split/fit_near_far_v1/`.

The separate native Habitat PathFinder check retained every row. Of 407, 403 original start positions were reported navigable and 398 could reach an official class viewpoint. For finite paths, median absolute released-versus-deployed geodesic discrepancy was 0.158 m, maximum 7.473 m. Geometry output `near_far_geometry.json`, SHA-256 `14e1435a99fab2cbec109384abee978daa67ebaa3538785edabb0be82ab46bb2`. This separate collection is used for mechanism learning; the untouched final held-out scenes remain sealed.
