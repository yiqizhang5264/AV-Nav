# 两个失败目录的主动复看评估

2026-12-20，HM3Dv1。已启动，终局结果以服务器记录为准。

## 范围与解释

- 使用 D:/BeliefMapNav/hm3dv1_failure_videos_4plus3.BDHE6J 下两个目录的全部 92 个不同 Episode，bad_stop_true_positive 12 个，false_negative 80 个。逐视频 UID、长度、散列与历史记录相符，包含 13 个场景、6 类目标。
- 服务器使用 R/data/episode_master_index.csv 重新生成清单，逐条核对原始数据分片、场景、索引、起始位姿、目标类别、合法视点和运行规格。以场景及分片内的行号识别 Episode。6s7QHgap2fW:6 的历史策略散列不同，保留并标记 baseline_policy_diff=1。
- 运行当前改进策略，按已有九集分层清单优先调度，然后继续余下 83 集，包括 p53SfW6mjZe:42。无条件根据历史名单运行，不按是否触发或是否成功选集。本批未增加原策略对照。当前成功数只能解读为旧失败样本在现配置下的成功数，不能据此估计因果恢复、全量净收益或原有成功退化。
- 使用 ch4_evidence:install 从出生点运行至实际 STOP 或 500 步。保留早期确认、每站两次替代、双点云停靠检查和原生确认。全局体素 0.15 m，种子 100，三轮复看及接管 96 步。历史 2,000 集的体素与运行条件须另列。本次不使用历史动作前缀、已缓存语义回答或强制触发。
- 两路导航主进程分别使用 GPU 0 和 GPU 2。每路有一组独立的 YOLOv7 与 MobileSAM 服务，使用本机原有的 DINO 14181 服务，朝向模型按实时余量选择另一张 GPU。每路本机 Qwen3.5-9B 使用 CPU 16 线程、bf16 和固定模型快照，不调用付费接口。新服务每 12 小时到期，剩余不足 3 小时在两集间换新，端口在启动时动态分配。

## 服务器证据

B 为 /home/zyq/AV-Nav/runs/ch4_live92_20261220b。R 为 /home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research。R/chapter4/ch4_live92_20261220b 指向 B。

|材料|相对 B 的路径|
|---|---|
|身份、顺序与启动配置|inventory/roster.csv、inventory/audit.json、queue.json|
|最新队列状态、调度事件|progress.json、events.jsonl、supervisor.log|
|服务计划、模型回执|services/gpu*/vision/plan.json、services/gpu*/qwen/plan.json 及 call_*.json|
|各次尝试|episodes/全局四位索引/attempt_编号/|
|动作、控制权与最终指标|每次尝试的 run/prefix.jsonl、run/active/events.jsonl、run/executed.json|
|终局审查与批量结果|每次尝试的 verified.json，B/results.jsonl 逐条追加，B/final.json 在队列结束后写入|

[调度器](../../scripts/ch4_live92.py) 与 [终局检查程序](../../scripts/ch4_live92_metrics.py) 固定为 a92f4315c69d687c7ea054c32e94a545d1815234。在线策略固定在另一独立工作树 683d46a09ef006cd7d0cae89ff012063883b058a。服务器 CSV 的 SHA-256 为 d8a95d5c2966658483ca39623509a6926d01efca358a4b3be7c85fbbb13c7ecf，队列 PID 为 3405169。

首轮启动目录 ch4_live92_20261220a 因独立视觉服务的旧版 PyTorch 不支持 expandable_segments，初始化失败，未执行 Episode。该次自启服务均已释放。修正调度器，仅将该分配器参数用于导航进程，重做清单核验后以新目录启动。策略与权重未改变。

## 复核与运行约束

```bash
cd /home/zyq/AV-Nav/runs/worktrees/axis90-a92f431
P=/home/zyq/miniconda3/envs/vlfm/bin/python
R=/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research
S=/home/zyq/AV-Nav/runs/ch4_canonical_2000_20261212/specs
B=/home/zyq/AV-Nav/runs/ch4_live92_20261220b
cat "$B/progress.json"
tail -n 8 "$B/supervisor.log"
```

启动时执行的命令如下。重现实验时 B 必须改为新目录，避免与运行中的队列重叠。

```bash
"$P" -B /home/zyq/AV-Nav/runs/worktrees/axis90-683d46a/scripts/ch4_ready_inventory.py --specs "$S" --exclude-pilot p53SfW6mjZe:42 "$R/data/episode_master_index.csv" "$B/inventory"
nohup setsid -f "$P" -Bu scripts/ch4_live92.py "$B" --gpus 0 2 > "$B/supervisor.log" 2>&1 </dev/null &
```

正常的失败终局和未触发均计入。未产出 executed.json 的异常最多尝试三次，保留每次独立目录。已有终局但核查未通过则列入 unresolved，不根据成绩决定是否重跑。运行完成后核验 92 个唯一 UID、缺失项、服务故障和审批来源。按原始标签、是否触发、是否提前确认、STOP 来源分层统计，区分确认、完成停靠和真实成功。
