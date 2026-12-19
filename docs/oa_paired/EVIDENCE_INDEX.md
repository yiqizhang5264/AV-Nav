# 证据定位

- [配对协议](../orientation_protocol.md) 记录主假设、输入与方向坐标约定。[背景干预](../oa_mask_diagnostic.md) 是追加分析。
- [数据和模型出处](sources.json) 记录分片、动作日志、几何参考来源和摘要。主模型校验值、软件版本、性能见 [summary.json](summary.json) 的 runs。服务器主目录为 `/home/zyq/AV-Nav/runs/ch4_orient_paired_20261219a/`。
- [案例框](hm_cases.jsonl) 的 t、box、rgb、target_pixels 标识原位置和离线目标覆盖。v1 和 v2 的 flag 依次表示正面存在分数和拟合的对称数。服务器的 rgb/manifest.json 可按 t 回查，原始事件见相邻目录 ch4_full_s42_20261218_a/run03/active/events.jsonl。
- [原地调向](turn_pairs.json) 可追溯至相邻 ch4_truncation_20261218 的 audit01 和 redetect01。[背景消融](masks.json) 对应 mask_float、masked_v1 和 masked_v2。归档中只保留小型数值结果。
- 服务器 paired/per_image.csv 含 1,726 行主比较，paired/scored.jsonl 保留原始字段。summary.json 中的轴线折叠、按 V2 对称数分层为事后补充，基础统计均与服务器一致。
