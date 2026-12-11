# 第四章独立测试与历史 2,000 集配对协议

2026-12-12 登记的研究对象是两种自然导航策略在相同起点的配对结果。历史 HM3Dv1 验证集的 2,000 个起点已经参与问题发现；16 个独立物理场景的 192 个已选起点用于最终泛化检验。登记时尚无最终候选算法工件。

## 预登记证据

服务器目录 `/home/zyq/AV-Nav/runs/ch4_final_protocol_20261212_a/full_native_v2/`。`protocol.json` 的 SHA-256 为 `77488e8b61425fd8c01386e8549b9cf85de3dd865a93b79a12805360a54e525e`。`blind_registration_check.json` 保留 Python 文件访问审查与两项提前解锁的拒绝记录。注册期间访问的唯一队列资料为 `cohorts_v1/register.json`，未打开独立起点行和终局。独立队列的预公布 SHA-256 为 `ecdd20f0e882b1d2178b5ef334dbbe820d259b5f82e10f84aa003db1a38a83f1`，历史队列为 `3834ee81c7e0597bf0ce7d52e8839569a13a190234396619df10305a50dc0be5`。完整基线仍在 `/home/zyq/AV-Nav/runs/ch4_native_2000_20261212_a/`。

通过自然环境终局定义每集结局。环境步数上限固定 500，提前 STOP 的轨迹保存完整动作、原始指标及最后状态。2,000 条原始历史轨迹中小于 500 步而末动作为非 STOP 的数量是 0。最终报告分别提供两数据集的失败转成功、成功转失败、SR 净百分点、SPL、步数、GPS 观测轨迹长度、Qwen 请求次数及每集耗时。置信区间按物理场景整组重采样 3,000 次。每个完整起点配对后再汇总效应；处理中只给配对进度。历史基线复用原签名和证据；独立测试原版与候选轮换先后顺序，各臂每集分别取得并释放共享 GPU 锁。末次动作后的未观测位移不计入基于 GPS 的路长。

## 候选工件接口

最终方法作者应在开发结束时生成真实的工件清单。执行器 `research/chapter4/frozen_candidate.py` 使用下列表项，清单可独立保存为 JSON。当前预登记没有创建候选清单或发布文件。

| 字段 | 实际含义 |
|---|---|
| `schema`，`status`，`method_id` | 接口版本 `ch4-online-adapter-v1`、真实方法固定后登记为 `frozen`、方法唯一标识 |
| `git_commit`，`worktree` | 40 位 Git 提交和专属干净工作树。入口、配置须与该提交中的文件内容一致 |
| `entrypoint`，`config` | 均为 `relative_path` 和 `sha256`。配置使用 JSON，交给策略的嵌套映射/序列只读 |
| `models` | 额外模型或表分别提供 `path` 和 `sha256`。没有额外模型时为空对象 |
| `canonical_runner_commit` | 原生宿主固定为 `52dd9ab7574fceead2595aa9de979be52eae987a` |
| `shared_services_sha256`，`native_environment_sha256` | 原 2,000 集登记的模型服务和部署环境散列 |
| `development_evidence` | 对固定前训练/开发材料逐项关联 `role`、`path`、`sha256` |
| `used_privileged_online_inputs` | 在线算法使用的观测须符合零样本 ObjectNav 约束。用 `false` 明确登记，并在代码审查中核实 |

独立入口须导出 `install(*, config, models, output_dir)`。该函数将方法接入已载入的 BeliefMapNav 原生进程。入口可采用独立模块，其他内部实现使用已固定工作树内唯一命名的绝对包名，以便与已载入的原生模块区分。宿主按原路线执行 RGB-D 观测、零样本导航、配对模型请求与 Habitat 评估，真实运行进程写入 `candidate_runtime.json`。工件指纹及真实自然终局一并写入单集 `candidate_completed.json`。离线判别结果、GP/视角探针、截断轨迹或只修改臂名都无法产生有效最终配对签名。

## 冻结后的运行入口

固定脚本为 `/home/zyq/AV-Nav/runs/worktrees/ch4-canonical-a26e0e4/research/chapter4/frozen_pair_protocol.py`，解释器为 `/home/zyq/miniconda3/envs/vlfm/bin/python`。以下命令使用实际完成并验证过的工件文件。`fit-check` 在预登记训练队列的首个源起点同时运行原版和候选，自然终局完成后才能生成发布证据。该配对只作工程集成核验。

```bash
python "$ENTRY" fit-check "$PROTOCOL" --artifact "$ARTIFACT" --artifact-sha256 "$DIGEST"
python "$ENTRY" release "$PROTOCOL" --artifact "$ARTIFACT" --artifact-sha256 "$DIGEST"
python "$ENTRY" run "$PROTOCOL" --role historical_discovery --artifact "$ARTIFACT" --artifact-sha256 "$DIGEST"
python "$ENTRY" run "$PROTOCOL" --role heldout --artifact "$ARTIFACT" --artifact-sha256 "$DIGEST"
python "$ENTRY" report "$PROTOCOL" --role historical_discovery --artifact "$ARTIFACT" --artifact-sha256 "$DIGEST"
python "$ENTRY" report "$PROTOCOL" --role heldout --artifact "$ARTIFACT" --artifact-sha256 "$DIGEST"
```

`ENTRY` 指向上述 Python 文件，`PROTOCOL` 指向预登记目录，`ARTIFACT` 和 `DIGEST` 在最终方法实际固定时赋值。实际执行应使用列出的服务器解释器。可恢复的失败尝试及其日志保留；重新调用同一份固定工件先核对已有单集凭据。两个测试分组分别生成 `complete_paired.json`。当前完成的是不接触最终数据行的登记及入口审计；真实候选集成、自然闭环终局和最终性能尚待测量。
