"""Run a single unforced BeliefMapNav episode in a fresh, identity-checked workspace.

The unmodified source_pair harness selects one real Habitat episode and collects
the task outcome. The selected hook sees normal policy observations only. This
wrapper does not read a saved action prefix or grant its hook oracle observations.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlparse


HERE = Path(__file__).resolve().parent
AV = Path('/home/zyq/AV-Nav')
HARNESS = AV / 'runs/worktrees/ch4-p02-split-2c75afd/research/chapter4'
DEFAULT_SPEC = AV / 'runs/ch4_canonical_2000_20261212/specs/0656.json'
FROZEN = {
    'source_pair.py': '25af55fdee328265cb088be7ed9aabca8d90e4124769c5096339ef1aadcd436d',
    'paired_trace.py': 'df50808460ae41ec71572b22019ef6d900553020c3c4bc3a9bd72e6ccb70af69',
    'voxel_memory.py': '87e253975f4d0824688eac8384cc182a945deed7101e9bc22b5a982cf21c69b8',
    'services.py': 'de939c755299c1c33df08a838f4518c531aa6a40b131d6efd7af2661b4cd5dd2',
}


def read(p):
    return json.loads(p.read_bytes())


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_harness():
    for name, expected in FROZEN.items():
        ensure(digest(HARNESS / name) == expected, 'harness changed: ' + name)
    sys.path.insert(0, str(HARNESS))
    import source_pair
    ensure(Path(source_pair.__file__).resolve() == HARNESS / 'source_pair.py', 'wrong harness')
    return source_pair


def install(sp, dst, spec, ident):
    ensure(ident['scene'] == spec['scene'] and ident['row_index'] == spec['row_index']
           and ident['split'] == spec['split'] and ident['category'] == spec['category']
           and ident['episode_sha256'] == spec['canonical_episode_sha256']
           and ident['shard_sha256'] == spec['shard_sha256'], 'scene/episode identity differs')
    # Only change the SLAM instance built by the live Habitat policy. Do not mutate
    # config/openspace/build.py on disk or global config defaults of other models.
    from vlfm.policy import habitat_policies as hp
    original = hp.build_slam
    voxel = float(os.environ['CH4_GLOBAL_VOXEL_M'])

    def live_slam(intrinsic, params):
        updated = dict(params, voxel_size=voxel)
        slam = original(intrinsic, updated)
        actual = float(slam.point_state.voxel_size)
        ensure(abs(actual - voxel) < 1e-6, 'SLAM voxel configuration did not propagate')
        with (dst / 'live_slam.jsonl').open('a') as f:
            f.write(json.dumps(dict(previous=float(params['voxel_size']), effective=actual,
                                    depth_range=[updated['depth_min'],updated['depth_max']],
                                    shape=updated['img_size'])) + '\n')
        return slam

    hp.build_slam = live_slam
    sys.path.insert(0, str(HERE))
    mod, entry = os.environ['CH4_SINGLE_HOOK'].split(':')
    module = importlib.import_module(mod)
    ensure(Path(module.__file__).resolve() == HERE / (mod+'.py'), 'wrong live hook')
    getattr(module, entry)(dst)
    if os.environ.get('CH4_FRONTIER_TRACE') == '1':
        import ch4_frontier_trace
        ch4_frontier_trace.install(dst)
    sp.save(dst/'single_env.json', dict(hook=mod+':'+entry, hook_sha256=digest(Path(module.__file__)),
            wrapper_sha256=digest(Path(__file__)), python=sys.executable, harness=FROZEN,
            spec_sha256=digest(Path(os.environ['CH4_SINGLE_SPEC'])), trace='prefix.jsonl',
            voxel_memory='bounded', voxel_m=voxel, budget=spec['step_budget'], seed=spec['seed'],
            qwen_port=os.environ['CH4_QWEN_PORT'], service_snapshots=json.loads(os.environ['CH4_SERVICE_SNAPSHOTS']),
            gpu=os.environ['CUDA_VISIBLE_DEVICES'], sha256_episode=ident['episode_sha256']))


def worker(dst, cap):
    sp = load_harness()
    spec = read(Path(os.environ['CH4_SINGLE_SPEC']))
    verify = sp.verify_active_dataset

    def verify_and_install(work, ident, destination):
        verify(work, ident, destination)
        install(sp, destination, spec, ident)

    sp.verify_active_dataset = verify_and_install
    # Vanilla policy entry, with hook installed above, then the pinned memory
    # operator and paired_trace installed by worker() around the final action.
    sp.worker(dst, 'baseline', cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dst',type=Path)
    parser.add_argument('--spec',type=Path,default=DEFAULT_SPEC)
    parser.add_argument('--gpu',type=int,default=2)
    parser.add_argument('--voxel',type=float,default=.15)
    parser.add_argument('--services',type=Path,required=True)
    parser.add_argument('--vision-services',type=Path)
    parser.add_argument('--hook',default='ch4_sector_live:install')
    a = parser.parse_args()
    dst = a.dst.resolve()
    ensure(not dst.exists(), 'destination exists')
    ensure(0 < a.voxel <= 1 and re.fullmatch(r'ch4_\w+:\w+', a.hook), 'bad hook or voxel size')
    ensure((HERE/(a.hook.split(':')[0]+'.py')).is_file(), 'hook module unavailable')
    sp = load_harness()
    import services
    spec = read(a.spec)
    ensure(spec['step_budget']==500 and spec['seed']==100 and spec['initial_fork'] is None,
           'unexpected budget, seed, or initial fork')
    ensure(digest(sp.HIST)==spec['runtime_sha256'] and
           digest(sp.REF/'source_manifest.json')==spec['source_manifest_sha256'] and
           digest(sp.POLICY/'vlfm/policy/base_objectnav_policy.py')==spec['policy_sha256'],
           'reference policy or runtime changed')
    q,v = a.services.resolve(), (a.vision_services or a.services).resolve()
    env = read(q/'ready.json')['env']
    vision = read(v/'ready.json')['env']
    settings = {k: env[k] for k in ('OPENAI_BASE_URL', 'BELIEFMAPNAV_LLM_MODEL')}
    settings.update({k:vision[k] for k in ('YOLOV7_PORT','GROUNDING_DINO_PORT','SAM_PORT','BLIP2ITM_PORT')})
    url = urlparse(settings['OPENAI_BASE_URL'])
    ensure(url.hostname=='127.0.0.1' and url.scheme=='http' and url.port and url.path=='/v1'
           and settings['BELIEFMAPNAV_LLM_MODEL']=='Qwen/Qwen3.5-9B','require local Qwen 9B')
    for port, route in [(url.port,'v1/models'), (int(settings['YOLOV7_PORT']),'yolov7'),
                        (int(settings['SAM_PORT']),'mobile_sam'),(int(settings['GROUNDING_DINO_PORT']),'gdino')]:
        ensure(services.ready(port,route), 'endpoint not ready: '+route)
    for key in ['CH4_RENDER_PHYSICAL_GPU','CH4_NATIVE_VOXEL_MEMORY','CH4_INITIAL_FORK','CH4_PILOT_QWEN_CACHE']:
        os.environ.pop(key, None)
    snapshots={str(p):digest(p/'plan.json')for p in [q,v]if (p/'plan.json').exists()}
    os.environ.update(settings, CH4_PAIRED_TRACE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      CH4_SINGLE_SPEC=str(a.spec.resolve()), CH4_SINGLE_HOOK=a.hook,
                      CH4_QWEN_PORT=str(url.port), CH4_GLOBAL_VOXEL_M=str(a.voxel),
                      CH4_SERVICE_SNAPSHOTS=json.dumps(snapshots), OPENAI_API_KEY='local')
    smoke = subprocess.run([sp.PYTHON,'-B',str(HARNESS/'p02_guarded_resume.py'),'--smoke'],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID'),
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=75)
    print(smoke.stdout.decode(errors='replace')[-1300:],flush=True)
    ensure(smoke.returncode==0 and b'RENDER_OK' in smoke.stdout,'offscreen rendering unavailable')
    print('policy/render GPU',a.gpu,'free MiB',services.free(a.gpu),'out',dst,flush=True)
    # source_pair.run_arm launches its own __file__ as the worker. Change only
    # this process-local module attribute, leaving both checkouts untouched.
    sp.__file__ = str(Path(__file__).resolve())
    sp.run_arm(dst,spec['scene'],spec['row_index'],spec['split'],'sector_live',500,a.gpu)
    ref = read(dst/'outcome.json')
    rows = [json.loads(x)for x in (dst/'prefix.jsonl').read_text().splitlines()]
    actions = [x['action']for x in rows]
    ensure((dst/'live_slam.jsonl').is_file() and 0<len(actions)<=500 and
           [x['t']for x in rows]==list(range(len(actions))) and
           (actions[-1]==0 or len(actions)==500) and 0 not in actions[:-1], 'incomplete live trajectory')
    sp.save(dst/'executed.json',dict(uid=ref['identity'],metrics=ref['metrics'],
            steps=len(actions),actions=actions,executed_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
            agrees_with_native_print=(actions==ref['actions']),seconds=ref['elapsed_s']))
    print('TERMINAL',ref['metrics'],'actual steps',len(actions),flush=True)


if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='worker' and sys.argv[3]=='sector_live':
        worker(Path(sys.argv[2]),int(sys.argv[4]))
    else:
        main()
