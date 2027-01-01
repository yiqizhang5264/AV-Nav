"""Spare P0 pairs, run from the unmodified experiment checkout.

The foreground runner advances from the head. This runner takes only whole
unopened pairs from the tail, and publishes both receipts at once. No writes
to the foreground progress, plans, logs, or per-arm files.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from collections import deque

POLICY = 'd281c0f5b559ce6a701ce63bb017ce651e44aa93'
PLAN = 'a10009f29aac5c74eb34ebdbd0ac4894fc72c54fb249a82f7bc06321ba02a6e3'
GPU = 2
RESERVE = 6
LIMITS = dict(cold=15360, warm=8960, vision_peak=6400, exclusive_upper=15872,
              samples=9, max_util=15, interval=5, max_lane_age=150)
SIBLINGS = ('ch4_init30_20261228a','ch4_assoc20_20261229a','ch4_p1pairs_20261231a',
            'ch4_joint28_20261231a')


def eligible(free, util, own, age, waiting, occupied):
    x = LIMITS
    return (waiting and not occupied and 0 <= age <= x['max_lane_age']
            and 0 <= util <= x['max_util'] and x['cold'] <= free + own < x['exclusive_upper']
            and free >= x['warm'] + max(0,x['vision_peak']-own))


def tag(row):
    return '%04d' % int(row['global_index'])


def publish(root, src, index, records):
    # Canonical receipt paths are needed by the joint-docking verifier.
    # Keep the actual receipts, runs and exit logs unmodified at the source.
    dst = root/'episodes'/index
    manifest = src/'published'/index
    manifest.mkdir(parents=True,exist_ok=True)
    if dst.is_symlink() and dst.resolve()==manifest.resolve():
        return
    for arm in 'AB':
        rec = records[arm]
        folder = Path(rec['path']).parent
        if (folder.parent != src/'episodes'/index/arm or rec['arm']!=arm or rec['gpu']!=GPU
                or rec!=json.loads((folder/'verified.json').read_bytes())
                or json.loads((folder/'exit.json').read_bytes())['code']!=0):
            raise ValueError('attempt mismatch')
        alias = manifest/arm/folder.name
        alias.mkdir(parents=True,exist_ok=True)
        for f in folder.iterdir():
            if f.name=='verified.json':continue
            link = alias/f.name
            if not link.is_symlink():link.symlink_to(f)
            if link.resolve()!=f.resolve():raise ValueError('wrong link')
        view = dict(rec,path=str(dst/arm/folder.name/'run'))
        receipt = alias/'verified.json'
        if not receipt.exists():
            with receipt.open('x') as out:json.dump(view,out,allow_nan=False)
        if json.loads(receipt.read_bytes())!=view:raise ValueError('wrong receipt')
    # symlink(2) cannot replace a path claimed in the meantime.
    dst.symlink_to(manifest,target_is_directory=True)


def main():
    os.nice(max(0,15-os.nice(0)))
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    import ch4_neg_batch as n
    b = n.b
    code = Path(__file__).resolve().parents[1]
    parent = b.R/'ch4_negpairs_20261231a'
    root = b.R/'ch4_p0_idle2_20270101a'
    read = b.read
    check = b.require
    check(b.HERE==Path.cwd() and b.sha(parent/'plan.json')==PLAN,'frozen plan')
    check(not subprocess.check_output(['git','status','--porcelain'],cwd=code),'scheduler checkout')
    plan = read(parent/'plan.json')
    # Use the frozen roster (checked byte-for-byte), never rescan live outcomes.
    n.roster = lambda:plan['rows']
    check(n.setup(POLICY)==plan,'runtime drift')
    check(read(b.MAIN/'queue.json')['limits']['cold_mib'] >= LIMITS['exclusive_upper'],'main gate')
    b.PORTS = range(33402,34002,3)
    cfg = dict(policy=POLICY,controller=b.head(code),parent=str(parent),plan_sha256=PLAN,
               seed=plan['seed'],dataset=plan['dataset'],env=plan['env'],limits=LIMITS,
               budget=plan['budget'],gpu=GPU,orientation=GPU,vision=GPU,qwen='cpu',
               ports=[b.PORTS.start,b.PORTS.stop],order='reverse untouched pairs, frozen arm order',
               reserve=RESERVE,hook=n.H,python=sys.executable)
    rows = plan['rows']
    def room(row):
        head = read(parent/'progress.json')
        idx = rows.index(row)
        return (head['stage'] not in ('complete','interrupted','check_required','needs_audit')
                and head.get('current',{}).get('uid')!=row['episode_uid']
                and not (parent/'episodes'/tag(row)).exists()
                and sum(not (parent/'episodes'/tag(r)).exists() for r in rows[:idx])>=RESERVE)
    def sample(slot=None):
        main = read(b.MAIN/'progress.json')
        lane = main['workers'][str(GPU)]
        lim = b.LIMITS
        busy = any(x.get('physical_gpu',x.get('gpu'))==GPU and x['stage']!='waiting_resources'
                   for k,x in main['workers'].items() if k!='batch')
        others = [read(b.R/d/'progress.json') for d in SIBLINGS]
        for q in others+[read(parent/'progress.json')]:
            if GPU in (q.get('gpu'),q.get('vision')):busy=True
        # Yield to joint docking whenever its own startup can use the policy card.
        other = others[-1]
        if other['stage'] not in ('waiting_p0','complete','needs_audit','interrupted'):
            if other['stage']!='waiting_resources' or other.get('sample'):busy=True
        ram = int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()
                       if x.startswith('MemAvailable:')))/2**20
        if (ram<lim['memory'] or os.getloadavg()[0]>lim['load']
                or b.shutil.disk_usage(b.R).free/2**30<lim['disk']
                or b.shutil.disk_usage('/dev/shm').free/2**30<lim['shm']
                or not b.live.services.ready(14181,'gdino')):return None
        def smi(field):
            return subprocess.check_output(['nvidia-smi','--query-'+field,
                '--format=csv,noheader,nounits'],timeout=12,text=True)
        devices={int(s.split(',')[0]):tuple(map(int,s.split(',')[1:]))
                  for s in smi('gpu=index,memory.free,utilization.gpu').splitlines()}
        if other['stage']=='waiting_resources' and max(devices[g][0] for g in (0,3))>=19456:
            busy=True
        own=0
        if slot:
            ports=read(slot.vision/'plan.json')['ports']
            groups={v['pid'] for v in ports.values() if v.get('gpu')==GPU}
            if len(groups)!=2 or set(ports)!={'sam','yolov7'}:return None
            seen=set()
            raw=subprocess.check_output(['nvidia-smi','-i',str(GPU),'--query-compute-apps=pid,used_memory',
                                          '--format=csv,noheader,nounits'],text=True,timeout=12)
            for line in raw.splitlines():
                pid,mb=map(int,line.split(','))
                try:group=pid if pid in groups else os.getpgid(pid)
                except ProcessLookupError:continue
                if group in groups:
                    seen.add(group)
                    own+=mb
            if seen!=groups:return None
        free,util=devices[GPU]
        if eligible(free,util,own,time.time()-lane['t'],lane['stage']=='waiting_resources',busy):
            return [free,util,own]
        return None

    def first():
        return next((r for r in reversed(rows) if room(r)),None)

    if sys.argv[1:]==['--check']:
        print('preflight',cfg['controller'],first()['episode_uid'] if first() else None,sample())
        return
    check(sys.argv[1:]==['--run'],'expected --run or --check')
    root.mkdir(exist_ok=True)
    lock=(root/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (root/'plan.json').exists():b.write(root/'plan.json',cfg)
    check(read(root/'plan.json')==cfg,'worker plan changed')
    b.write(root/('start_%d.json'%time.time_ns()),dict(pid=os.getpid(),argv=sys.argv,
            hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version',
                                               '--format=csv'],text=True)))
    class Runner(b.Runner):
        def status(self,stage,**extra):
            state=dict(time=time.time(),stage=stage,pid=os.getpid(),gpu=GPU,current=self.active,
                       published=list(self.pairs),completed_pairs=len(self.pairs),**extra)
            b.save(root/'progress.json',state)
            print(time.ctime(),stage,self.active,extra,flush=True)
            if stage=='nonterminal_error':
                raise RuntimeError('spare worker yielded after a nonterminal error')
        def admit(self,preferred):
            check(preferred in (None,GPU),'wrong paired device')
            buf=deque(maxlen=LIMITS['samples'])
            last=0
            while True:
                if self.active['arm']==self.row['order'][0]:
                    check(room(self.row),'primary runner approached reserved gap')
                check(not (parent/'episodes'/tag(self.row)).exists(),'row already claimed')
                try:shot=sample(self.slot)
                except (OSError, ValueError, KeyError,subprocess.SubprocessError) as e:
                    print(repr(e),flush=True)
                    shot=None
                if not shot:
                    buf.clear()
                    if self.slot:self.release()
                else:
                    buf.append(shot)
                if len(buf)==buf.maxlen:
                    if self.slot:
                        check(all(p.poll() is None for p in self.slot.procs.values()),'services exited')
                        self.status('admitted',samples=list(buf))
                        return
                    self.slot=b.Private(root,GPU)
                    self.slot.env['CH4_OA_GPU']=str(GPU)
                    self.status('private_services',samples=list(buf))
                    self.slot.ready()
                    buf.clear()
                    last=0
                    continue
                if time.time()-last>90:
                    last=time.time()
                    self.status('warming' if self.slot else 'waiting_resources',sample=shot)
                time.sleep(LIMITS['interval'])

    runner=Runner(root,plan)
    if (root/'pairs.json').exists():runner.pairs=read(root/'pairs.json')
    try:
        while True:
            row=first()
            if not row:break
            runner.row=row
            uid=row['episode_uid']
            records={}
            try:
                for arm in row['order']:
                    rec=runner.submit(row,arm,GPU)
                    check(rec['uid']==uid and rec['arm']==arm and rec['gpu']==GPU and
                          rec['hook']==n.H[arm],'unexpected receipt')
                    records[arm]=rec
                    runner.status('verified',arm=arm)
                pair=n.compare(records['A'],records['B'])
                publish(parent,root,tag(row),records)
                runner.pairs[uid]=pair
                b.save(root/'pairs.json',runner.pairs)
                runner.status('published',uid=uid)
            finally:runner.release()
            # Let other queues see the B receipt and take the next window first.
            runner.active={}
            runner.status('yield_to_joint')
            time.sleep(155)
        runner.status('complete')
    except BaseException:
        runner.status('check_required',error=traceback.format_exc()[-1200:])
        raise


if __name__=='__main__':
    main()
