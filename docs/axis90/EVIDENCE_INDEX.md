# 第四章复看证据索引

|结论|可核查资料|
|---|---|
|旧 92 集停止并从头切换至近期可靠表面版|ch4_reconcile92_20261220a 下 previous_stop.json、queue.json、inventory/roster.csv，逐集 run/single_env.json、run/active/events.jsonl、run/active/switch_*.npz 和 verified.json。策略 fb577fc，验收 a99fbf5|
|DYehNKdT76V:75 只重置缓存仍误停，t84 的实例反证改变了 t97 可选对象表面|[反证、来源与分支](dy75_reconcile.md) · ch4_instance_contradiction_20261220a 下的 replay_guards.json、native_controls.json、branch_audit02.json、sensitivity.json|
|同一反证下原生历史子集超时，近期表面从出生点执行成功|[完整导航](dy75_reconcile.md) · online_final.json、fresh_final.json、live02 和 live03 的 active/events.jsonl、golden_final 和 golden_fresh 的 motion.jsonl|
|DYehNKdT76V:75 原生停止所用的点来自扶手椅，后续反证未使目标切换|[单集审计](dy75.md)、ch4_dy75_audit_20261220a/point_audit01.json、poses01/results.json、ch4_live92_20261220b/episodes/0590/attempt_01/run/worker.log|
|两目录 12+80 集清单逐一匹配，已开始执行|[运行记录](live92.md)、服务器 ch4_live92_20261220b/inventory/roster.csv、queue.json、progress.json、episodes/ 下的每集轨迹|
|t269 条件分支在首站确认并转入接近，t271 安全 STOP。前 269 个动作与旧轨迹相同|[报告](early.md)、[代码](../../scripts/ch4_evidence.py)、[测试](../../tests/test_ch4_early_review.py)、服务器 ch4_early_review_20261220a/fork01 下的 active/events.jsonl、qwen.json、result.json 和上级目录 terminal.json|
|单图 t234 存在床点占多数的共享点云，最终控制器拒绝。t269、t271 同站两次接口通过，未运行新终局|[单站实验](single.md)、[控制器](../../scripts/ch4_evidence.py)、[单测](../../tests/test_ch4_active_single.py)、服务器 ch4_active_single_20261220a 下的 orders.json、match_01.json、match_02.json、dry03、dry04、infer02、infer03 和 chat02、chat03|
|t237 实拍截断后，第二次 B 替代触发并找到新路径，仅验证至控制请求|[当前控制器](../../scripts/ch4_evidence.py)、[重规划](../../scripts/ch4_sector_live.py)、[回放](../../scripts/ch4_station_retry_probe.py)、[单测](../../tests/test_ch4_station_retries.py)、服务器 ch4_station_retry_20261220a/probe01/result.json|
|t219 原生通过，t237 实到点无法离散取全，另一轨迹历史核恢复空间连接|[离线报告](boundary.md)、[角度](../../scripts/ch4_boundary_aim.py)、[边界检验](../../scripts/ch4_boundary_probe.py)、本机 ch4_evidence_guard_20261220a/angle_01.json、boundary_02.json|
|t258 继承三轮，t295 取景通过、空间关联仍不足|[报告](guard.md)、[新控制器](../../scripts/ch4_evidence.py)、[固定回放](../../scripts/ch4_guard_check.py)、服务器 ch4_evidence_guard_20261220a/check03|
|抱枕归属控制及 243 动作自然终局|[离线干预](../../scripts/ch4_guard_overlap.py)、服务器 overlap03/leave_class_out.json、audit_live01/audit.json 和 live01/active/events.jsonl|
|从出生点 313 动作，原生 STOP，零次联合请求|[整集报告](birth.md)、[动作与控制权核验](../../scripts/ch4_birth_check.py)、服务器 ch4_birth_s42_20261219a/audit_run04/audit.json|
|t258 重复编号与 t308 末轮拒绝|[实例检查](../../scripts/ch4_birth_identity.py)、[边界重算](../../scripts/ch4_birth_envelope.py)、服务器 track04/identity_audit.json 与 audit_run04/envelope.json|
|三站关联、语义确认、原生停靠和错误实例拒绝|[闭环报告](docking.md)、[分支指标](docking.csv)、[接入代码](../../scripts/ch4_assoc_policy.py)、[终点审计](../../scripts/ch4_assoc_terminal.py)|
|C 的画幅边界与新旧落点|[旧版几何](c_framing.csv)、[取景对照](pose_fit.csv)、[决策链](pose_fit.md)|
|历史写入拒绝以及 5,245 个未命中点|服务器 ch4_assoc_20261219a/seeds09/trace.json 和 ablation.json，见[复现命令](association.md)|
|末轮三站空间关联|[六向数据](association.csv)、[关联实现](../../scripts/ch4_assoc.py)、[真值审计](../../scripts/ch4_assoc_audit.py)|
|模型职责对照|[8 个请求与结论](association_review.csv)、服务器 cpu01 目录的每组原始回答、[构造脚本](../../scripts/ch4_assoc_review.py)|
|配准误差|服务器 sensitivity.json、guard.json 及[诊断脚本](../../scripts/ch4_assoc_guard.py)|
