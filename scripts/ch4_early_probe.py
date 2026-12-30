"""Run exactly one isolated natural episode under the existing queue limits."""
import os
import ch4_conflict_probe as parent

probe, batch = parent.probe, parent.batch
HOOK = 'ch4_early_live:install'


def prepare(commit, uid):
    cfg=parent.prepare(commit,uid)
    batch.HOOKS['B']=cfg['hooks']['B']=HOOK
    batch.PORTS=range(31002,31998,3)
    cfg.update(port_range=[batch.PORTS.start,batch.PORTS.stop])
    for name in ('ch4_early_live.py','ch4_early_probe.py'):
        cfg['sources'][name]=batch.sha(batch.HERE/'scripts'/name)
    return cfg


if __name__=='__main__':
    os.nice(max(0,12-os.nice(0)))
    probe.prepare=prepare
    batch.census=parent.spare.census
    probe.main()
