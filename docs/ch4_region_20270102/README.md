# 复核索引

数据在 /home/zyq/AV-Nav/runs/ch4_region_audit_20270102。所有脚本在独立 worktree 开发。此目录只放离线分析与聚合证据，不提供在线查询接口。

## RESEARCH_PROGRESS

2027-01-02 14:37 CST 开始。冻结 HM3Dv1 主评估前 1805 条，完成 20 场景地面和语义射线核查，完成 4ok3usBNeis:61 的 6 个固定前沿分支、独立分割、Qwen 复核和固定目标接近。尚未进行解除目标锁定后的整策略重评。单元测试共 453 项，跳过 4 项，其余通过。详情见 [研究记录](report.md)。

## DECISION_LOG

仅对类别与中心同时唯一匹配的全部合法实例做负面判断。地面由近邻顶点改为受距离限制的最近标注三角面，覆盖率由 53.3% 变为 92.0%。不将房间功能投票、目标语义实例或合法距离传给控制器。不把已测试的前沿、半径、旋转代价或同场景结果用作上线参数。密集回访以同时间窗口比较。闭环前不更新主评估策略或指标。

## EVIDENCE_INDEX

服务器保留 full/inputs.json、full/data.jsonl、ground.jsonl、fronts.json、fork1/result.json、yolo3/detections.jsonl、cloud1/trace.json、cloud1/E_10.json、q2.json、go.json 及 approach/result.json。图像与模型不在 git 内。控制代码在同一分支 scripts/ch4_region_audit.py、ch4_region_ground.py、ch4_frontier_fork.py、ch4_frontier_detect.py、ch4_frontier_cloud.py、ch4_frozen_approach.py。冻结分支是从 B 臂 t382 开始的诊断，E_10 是 t392，目录 approach 内的 E_21 是 t413。

本机的结果目录包含单文件证据页、离线计算脚本及导出的统计。依次运行 python room_stats.py、python sensitivity.py、python rankings.py 可重算统计和排序，需在隔离新目录中准备以下工件。

- full/data.jsonl.gz、ground.jsonl.gz、full/inputs.json 以各自 basename 放置。
- votes.csv 是官方统计压缩包内 Per_Scene_Region_Weighted_Votes.csv，SHA256 2e818cc3f63cf1f6d2f67cb7855c7fff2e089fd0145afdcd6a646ef87c875821。
- B 组 run/merge_images/1 下 370.jpg 至 383.jpg 放入 trace/，原 382.jpg 的哈希及反读方法见 readout_382.json。用支持 cv2 的环境执行 readout_382.py。
- 主数据提取命令已在 full/inputs.json 固化。小分支执行 scripts/ch4_frontier_fork.py <研究目录> <B运行目录> <新输出> <fronts.json> --start 382。接近诊断执行 scripts/ch4_frozen_approach.py <研究目录> <B运行目录> <新输出> <go.json> --start 382 --source <六分支输出> --limit 108。
- YOLO 探测使用独立进程，权重校验 b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb。加载器会将权重路径转为小写，使用与输出平级的 runtime 软链接指向 B 工作区，传入 ../runtime。CPU FP32 没有经过 JIT 导出，不能声称与在线 GPU 半精度数值完全一致。
- Qwen 使用本地 strive-qwen 的 Python 和 ch4_assoc_20261219a/cpu_mirror，执行 scripts/ch4_local_chat.py 的 Engine.generate，输入 cloud1/E_10.json。无付费请求，无线上服务复用。
