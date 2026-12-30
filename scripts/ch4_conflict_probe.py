"""One private reset, with the same terminal and identity audits as assoc20."""
import os

import ch4_spare_probe as spare


probe, batch = spare.probe, spare.b
HOOK = 'ch4_conflict_live:install'
GPU = 1


def prepare(commit, uid):
    cfg = spare.prepare(commit, uid)
    batch.HOOKS['B'] = cfg['hooks']['B'] = HOOK
    # init30 uses 3/0 and assoc20 uses 2/3/0. Never take a window on those
    # GPUs. The two main workers on 1 must both be running and past startup.
    # Runner.admit resets its 9-sample, 5-second window after service startup.
    batch.LIMITS.update(gpu_order=[GPU], main_lanes={str(GPU): 2}, main_age=120,
                        cold=24576, warm=18432, mean_util=60, window=9)
    batch.PORTS = range(30000, 30999, 3)
    cfg.update(port_range=[batch.PORTS.start, batch.PORTS.stop],
               devices=dict(policy=GPU, orientation=GPU, vision=GPU, qwen='cpu'))
    for name in ('ch4_binding_live.py', 'ch4_conflict_live.py', 'ch4_conflict_probe.py'):
        cfg['sources'][name] = batch.sha(batch.HERE / 'scripts' / name)
    return cfg


if __name__ == '__main__':
    # Increase only this process's niceness; children inherit the same setting.
    os.nice(max(0, 12 - os.nice(0)))
    probe.prepare = prepare
    batch.census = spare.census
    probe.main()
