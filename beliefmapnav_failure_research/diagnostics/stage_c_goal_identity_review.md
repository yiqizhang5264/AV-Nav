# 阶段 C　HM3D 目标实例编号的全量资源核查

2026-12-03。在六帧抽样中，`4ok3usBNeis:88` 通过几何和图像校验，却因两个目标 ID 的类别身份冲突而无法释放像素。为界定同一问题的影响范围，本次在服务器上离线读取全部 2,000 集使用的目标记录、场景语义表及已有运行时实例核查。未执行策略推理或新增渲染。

## 比对的对象

先按原始数据行号、行 SHA-256、压缩数据文件 SHA-256、完整几何复盘的 `goals_key` 对齐每集。按当时的 source_root、stderr 配置中的 scenes_dir 和 episode 场景路径定位 `.semantic.txt`。每个目标读取数据集的 `object_id`、`object_name` 和合法视点数，检查名字末尾的编号，再以数值 ID 对场景表查类别。比较的是实例名词干（例如 `couch_162` 的 couch），任务层使用的 sofa 类可含多个细类。同义词单列，邻位同名只作为可能错位的线索。已有语义渲染查过的目标另与 Habitat 运行时 `semantic_id`、实例名称和类别名称联结。[核查脚本](../scripts/audit_goal_semantic_identity.py)

## 核查结果

20 个场景共用了 97 个场景—任务类别组合，有 432 个目标实例记录，全部有合法视点。其中 420 个在同号位置按标准化名称匹配，12 个显示不同的具体类别；数值 ID 在表中不存在、数据集实例名末尾编号不符、仅因配置的常用词别名产生差异，这三项均为 0。92 个组合的目标全部同号同名，覆盖 1,901 集（1,199 个成功，702 个失败）。这说明按同号关联至少通过了名称校验；同类物体彼此相邻或身份互换时，类别相同仍不能证明空间位置对应。

12 个冲突集中在 `4ok3usBNeis`。21 个跨运行根目录读取的场景—目标组合未出现表散列分歧。

|任务类别|同号相符 / 目标数|数据集目标名 → 场景表同号原始类别|涉及成功 / 失败集数|
|---|---:|---|---:|
|bed|0/2|bed_201 → nightstand，bed_419 → dresser|23 / 1|
|chair|3/8|armchair_292 → lamp table，dining chair_303 → wall，dining chair_304 → kitchen cabinet，desk chair_476 → trinket，armchair_489 → door|18 / 0|
|sofa|0/2|couch_162 → window，couch_271 → blanket|20 / 0|
|toilet|0/2|toilet_88 → towel，toilet_381 → trash can|14 / 7|
|tv_monitor|0/1|tv_285 → entertainment set|16 / 0|

这五组包含 99 集（91 个成功、8 个失败），其中 18 个 chair Episode 同时拥有同号相符和冲突的目标。这个覆盖数不能给出失败归因、可恢复数或受影响的 SR。原始 ObjectNav 使用集合中的合法视点进行几何评估；本次发现约束的是将该集合对应到当前语义图像中的具体物体时能得到的结论。

已有渲染为 38 个 Episode 的 22 个组合提供了运行时对象表比对，覆盖 80 个目标。22 个组合在主索引共被 474 集引用，仅上述 38 集实际有本批渲染。冲突项中，仅 toilet 的两个 ID 有运行时对象表旁证，其余 10 个冲突的证据层级为文件比对。其余 75 个组合尚无本批运行时核查。

在该场景的全部 15 个目标上，原 ID 有 3 个同名，偏移 −2 时有 14 个同名，12 个同号冲突均可在 −2 处找到相同类别。相邻多张 dining chair 可同时与一个名字匹配。跨所有场景在 0、−2 处同名的数量分别为 420、99。当前数据支持追查该场景的数据集与语义资产是否来自不同编号版本。要恢复具体物理实例，仍需对齐场景版本或使用物体空间位置、形状与给定视点验证唯一性；保留原始 ID 和 SR，不将邻位同名自动用于释放像素。

## 可复核产物

服务器独立研究目录下的 `diagnostics/stage_c_goal_identity_01/keys.jsonl` 按组合保存全部目标、原始编号、原名、当前表名、合法视点数、附近编号同名命中、运行时旁证、数据文件与场景表散列、关联 Episode UID 和成败数。该文件 SHA-256 为 `f1cf8e53e1cd3bc98d78cbf3b5adc2a0ac6e6f4db894742dda25c0ec7534a1b5`。`summary.json` 保存全量覆盖和输入 SHA-256。[38 集窗口核验](stage_c_semantic_review.md)

```bash
/home/zyq/miniconda3/envs/vlfm/bin/python scripts/audit_goal_semantic_identity.py \
  data/episode_master_index.csv diagnostics/full_opportunities_01/episodes.jsonl \
  diagnostics/stage_c_semantic_01/windows.jsonl diagnostics/stage_c_goal_identity_01
```
