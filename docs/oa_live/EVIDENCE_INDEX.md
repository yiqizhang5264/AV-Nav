# 证据索引

服务器主目录为 `/home/zyq/AV-Nav/runs/ch4_oa_live_20261219b`。G0 至 G3 为四个独立单集目录。该目录内的工作树 `code` 固定在 0eac322，补充诊断工作树 `cap3/code` 固定在 e4bb97b。结果和分析存放于 `results/docs/oa_live`。

|核查内容|在线或回放文件|实现和汇总|
|---|---|---|
|首次自由运行分叉|同级 ch4_oa_live_20261219a/unmatched.json、G0/prefix.jsonl、G0/exit.json|与 ch4_full_s42_20261218_a/run03/prefix.jsonl 对比|
|数据及代码身份|各组 identity.json、single_env.json、launch.json、live_slam.jsonl、hydra_overrides.json|[汇总](paired.json) 中各组 environment|
|条件控制|condition.json 和各组 condition.jsonl、prefix.jsonl|[前缀控制](../../scripts/ch4_oa_condition.py) 及 paired.json 中 forced_changes|
|t190 在线检测和几何|各组 active/events.jsonl 的 obs、trigger，active/signal/t0190_box00/geometry.json|[附加核验](appendix.json) 的 obs_sha、geometry_sha|
|朝向原始输出和输入|active/oa_*.png、oa_stderr.log、events.jsonl 中 oa_loaded、oa_prediction、orientation|[在线接入](../../scripts/ch4_oa_live.py#L95) 与 [方向换算](../../scripts/oa_score.py#L40)|
|选点与执行|active/events.jsonl 中 proposal、station_order、route、control、exposure、station_failure|[控制器](../../scripts/ch4_sector_live.py#L188) 和 [可行域](../../scripts/ch4_local_sector.py)|
|跨轮跟踪|trigger 的 lineage 和 track，update 的 center，deferred 的 reason|[历史匹配](../../scripts/ch4_sector_live.py#L105) 及 [三维关联](../../scripts/ch4_live_signal.py)|
|联合复核|review_request 对应的末轮文件、review_response 原始内容和 review 解析结果|[解析器](../../scripts/ch4_sector_review.py#L162) 及 appendix.json 的 original_answers|
|终局归属|各组 worker.log 最后一个 Step、final_result.txt、executed.json、exit.json|[审计程序](../../scripts/ch4_oa_audit.py) 与 [统计程序](../../scripts/ch4_oa_results.py)|
|真实目标像素与距离|sem_G0.json 至 sem_G3.json、cap3/sem_G3.json|[终局回放](../../scripts/ch4_review_semantics.py)，未传入策略|
|几何代理与敏感性|本机 runs/ch4_joint_20261218/trip01 中的 poses.json 和三份 RGB-D 数据，runs/ch4_full_s42_20261218_a/run03/identity.json|[独立参考](../oa_paired/README.md)、[覆盖率](center_check.json)、[作图代码](../../scripts/ch4_oa_figure.py)|

## 复现实验的主要命令

以下为按实际配置整理的命令。每次使用新的空输出目录。保持服务独立，仅在同一套视觉服务对应的上一个策略进程退出后复用该服务。空闲显存及端口需要按当时设备状况重新检查。

```bash
PY=/home/zyq/miniconda3/envs/vlfm/bin/python
AV=/home/zyq/AV-Nav
BASE=$AV/runs/worktrees/sector-4c0a95fa
REF=$AV/runs/ch4_full_s42_20261218_a/run03
RESEARCH=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
# W 指向固定 0eac322 的工作树，OUT 为新路径，S 为新服务目录
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
"$PY" -uB "$BASE/scripts/ch4_multiservice.py" "$S" --qgpu 0 --vision-gpu 3 --base 17830 --seconds 9900 --memory-fraction .48 > "$OUT/service.log" 2>&1 &
"$PY" -B "$W/scripts/ch4_oa_condition.py" "$REF/prefix.jsonl" "$OUT/condition.json" 190
export CH4_OA_PREFIX="$OUT/condition.json"
# 等待 ready.json 后逐臂启动。以下为 G1 示例
CH4_OA_ARM=G1 CH4_OA_GPU=3 "$PY" -uB "$W/scripts/ch4_single_env.py" "$OUT/G1" --services "$S" --gpu 0 --voxel .15 --hook ch4_oa_condition:install
# 仅在终局后进行语义回放
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID "$PY" -B "$W/scripts/ch4_review_semantics.py" "$RESEARCH" "$OUT/G1" "$OUT/sem_G1.json"
# 四组完成后，由分析工作树执行
"$PY" -B scripts/ch4_oa_results.py "$OUT" "$OUT/paired.json"
"$PY" -B scripts/ch4_oa_appendix.py "$OUT" "$OUT/appendix.json"
```

|组|策略 GPU|朝向 GPU|视觉服务|离线回放 GPU|
|---|---|---|---|---|
|G0|0|不用|共享主服务|2|
|G1|0|3|共享主服务|0|
|G2|3|2|visionG2，GPU3，端口基数 17840|2|
|G3|3|3|visionG3，GPU2，端口基数 17850|3|

独立视觉服务使用 ch4_multiservice.py 的 `--kind vision --seconds 4200`，并对 ch4_single_env.py 加 `--vision-services` 指向对应服务。各组都使用 17830 的本地 Qwen 和历史 14181 的 DINO。G3 三轮附加检验用 e4bb97b 和 `CH4_OA_GLOBAL_ROUNDS=3`，策略与朝向均在 GPU3，复用已完成 G2 的视觉服务。串行调度脚本仅启动了 G0，资源变化后其余组单独启动。模型加载配置与文件哈希见各组的 oa_model，检测服务的代码哈希见 service_hash。

本机从工作树执行 `python scripts/ch4_oa_figure.py docs/oa_live/paired.json ../../runs docs/oa_live/trajectories.png` 生成图，`python scripts/ch4_oa_coverage.py docs/oa_live/paired.json ../../runs 新文件.json` 复算几何覆盖率。图使用 Microsoft YaHei。
