"""GPU 0 admission adapter only. Run from the pinned experiment directory."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

POLICY='2935114044ffa6ce7e781a4735ae4f882f072238'
PLAN='ed10963d36d412067694a42c44e561e0395eba45b611e1ddbf6085c21bf969a2'
COLD=17920
WARM=11520
VISION=6400
SPLIT=19456
GPU=0


def permitted(free, own, main_stable, queues, reserve_split=False):
    """Require headroom after private vision reaches its full footprint."""
    total=free+own
    if not main_stable or total<COLD or free<WARM+max(0,VISION-own):
        return False
    if reserve_split and total>=SPLIT:
        return False
    count=0
    for stage,devices,allowed,threshold,preferred,age in queues:
        if stage in ('complete','interrupted','needs_audit','check_required'):
            continue
        if GPU in devices:
            if stage!='running' or age<180:
                return False
            count+=1
        elif not devices and GPU in allowed and preferred in (None,GPU) and total>=threshold:
            return False
    return count<=1


def main():
    controller=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    import ch4_dock14 as d
    b=d.b
    policy,folder,*opts=sys.argv[1:]
    root=Path(folder).resolve()
    require=b.require
    require(b.HERE==Path.cwd() and policy==POLICY and b.head(b.HERE)==POLICY
            and root==b.R/'ch4_dock14_20270101a' and opts in ([],['--check']),
            'wrong policy, directory or options')
    require(b.sha(root/'plan.json')==PLAN and not subprocess.check_output(
            ['git','status','--porcelain'],cwd=controller),'scheduler or cohort changed')
    require(d.setup(policy)==d.read(root/'plan.json'),'policy or run drift')
    original=d.metrics.allow
    veto=root/'spare0.disabled'
    def allow(g,free,used,main_stable,queues):
        if g!=GPU or veto.exists():
            return original(g,free,used,main_stable,queues)
        split=False
        if free+used>=SPLIT:
            other=d.read(b.R/d.PRIOR/'progress.json')
            lane=d.read(b.MAIN/'progress.json')['workers'].get('2',{})
            split=(other['stage']=='waiting_resources' and lane.get('stage')=='waiting_resources'
                   and time.time()-lane['t']<=180 and 12288<=lane.get('free_mib',0)<16384)
        return permitted(free,used,main_stable,queues,split)
    d.metrics.allow=allow
    status=d.Runner.status
    meta=dict(scheduler=b.head(controller),gpu0_cold=COLD,gpu0_warm=WARM,vision_peak=VISION,
              original_policy=policy,plan_sha256=PLAN)
    print(time.ctime(),'GPU0 admission',meta,flush=True)
    if opts:
        print('policy and original plan verified',d.census(None),flush=True)
        return
    def record(self,stage,**details):
        return status(self,stage,**details,**meta)
    d.Runner.status=record
    sys.argv=[sys.argv[0],policy,str(root)]
    d.main()


if __name__=='__main__':
    main()
