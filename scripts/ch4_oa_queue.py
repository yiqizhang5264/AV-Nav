"""Continue the live four-arm diagnostic after the externally launched G0.
A separate detached checkout holds the policy throughout the experiment.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1]).resolve()
code = root/'code'
src = code/'scripts'
services = root/'services'
ref = Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research')
py = '/home/zyq/miniconda3/envs/vlfm/bin/python'
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
                  NUMEXPR_NUM_THREADS='4', CUDA_DEVICE_ORDER='PCI_BUS_ID')
cfg = json.loads((services/'plan.json').read_bytes())
end = cfg['start'] + cfg['lease_s']

def log(*x):
    print(time.strftime('%F %T'), *x, flush=True)

def room(gpu):
    return int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free',
                                        '--format=csv,noheader,nounits']).strip())

def wait(check):
    while not check():
        if (services/'released.json').exists() or time.time()>end-300:
            raise RuntimeError('service lease expired')
        time.sleep(8)

def launch(path, args, **env):
    log('launch', args, env)
    with path.open('xb') as f:
        rc = subprocess.call([py,'-uB', *args], cwd=code, stdout=f, stderr=subprocess.STDOUT,
                             env=dict(os.environ, **env))
    log('exit',rc,path.name)
    return rc

def replay(k):
    if not (root/k/'executed.json').exists():
        log('missing terminal', k)
        return
    wait(lambda: room(0)>=3500)
    launch(root/('replay_'+k+'.log'),[src/'ch4_review_semantics.py',ref,root/k,
           root/('sem_'+k+'.json')], CUDA_VISIBLE_DEVICES='0')
    launch(root/('after_'+k+'.json'),[src/'ch4_oa_audit.py',root])

log('conditioned on a frozen observation/action prefix')
os.environ['CH4_OA_PREFIX']=str(root/'condition.json')
for k in ('G0','G1','G2','G3'):
    if (root/k).exists() or (root/(k+'.log')).exists():
        raise RuntimeError('refusing to overwrite '+k)
    wait(lambda:room(0)>=14700 and room(1)>=(7900 if k=='G2' else 2700))
    if time.time()>end-1800:
        raise RuntimeError('insufficient remaining lease')
    rc = launch(root/(k+'.log'),[src/'ch4_single_env.py',root/k,'--services',services,'--gpu','0',
            '--voxel','.15','--hook','ch4_oa_condition:install'],CH4_OA_ARM=k, CH4_OA_GPU='1')
    if rc and not (root/k/'executed.json').is_file():
        raise RuntimeError('inspect failed arm '+k)
    replay(k)
if all((root/k/'executed.json').is_file() for k in ('G0','G1','G2','G3')):
    (services/'release.request').touch(exist_ok=False)
log('finished')
