"""Unforced association policy with bounded allocation and passive audit logging."""
import atexit
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np


def write(f, obj):
    with f.open('x') as stream:
        json.dump(obj, stream, indent=1)


class Core:
    # The world/embedding table and voxel sizes remain those of the deployed policy.
    def __init__(self, orig, capacity):
        self.orig = orig
        self.capacity = capacity

    def __getattr__(self, name):
        return getattr(self.orig, name)

    def HashMap(self, count, *args, **kw):
        if count != 50000000:
            raise ValueError('unexpected map size')
        return self.orig.HashMap(self.capacity, *args, **kw)


def emit(stream, data):
    buf = io.BytesIO()
    np.save(buf, data, allow_pickle=False)
    stream.write(buf.tell().to_bytes(8, 'big'))
    stream.write(buf.getbuffer())
    stream.flush()


def read_array(stream):
    size = int.from_bytes(stream.read(8), 'big')
    if not 0 < size <= 512 * 1024**2:
        raise ValueError('array size')
    buf = io.BytesIO()
    while buf.tell() < size:
        chunk = stream.read(size - buf.tell())
        if not chunk:
            raise EOFError('short mask worker response')
        buf.write(chunk)
    buf.seek(0)
    return np.load(buf, allow_pickle=False)


def mask_worker():
    # Native SAM2 call on a second device. Never send simulator data except the original RGB.
    import torch
    from ultralytics import SAM
    out = os.fdopen(os.dup(sys.stdout.fileno()), 'wb')
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    net = SAM(os.environ['BELIEFMAPNAV_SAM2_WEIGHTS'])
    with torch.inference_mode():
        while sys.stdin.buffer.read(1):
            pic = read_array(sys.stdin.buffer)
            masks = net(pic, verbose=False)[0].masks
            data = masks.data.cpu().numpy() if masks else np.empty(0, bool)
            emit(out, data)


class SplitSAM:
    def __init__(self, weights):
        if Path(weights).resolve() != Path(os.environ['BELIEFMAPNAV_SAM2_WEIGHTS']).resolve():
            raise ValueError('SAM2 weights')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ['CH4_SAM2_GPU'])
        self.child = subprocess.Popen([sys.executable, '-uB', str(Path(__file__).resolve())],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        atexit.register(self.close)

    def __call__(self, pic, verbose=False):
        import torch
        self.child.stdin.write(b'x')
        emit(self.child.stdin, pic)
        data = read_array(self.child.stdout)
        return [SimpleNamespace(masks=SimpleNamespace(data=torch.from_numpy(data)) if data.size else None)]

    def close(self):
        self.child.stdin.close()
        try:
            self.child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.child.terminate()
            self.child.wait()
        self.child.stdout.close()


def install(dst, *, controller_type=None):
    import torch
    import ch4_assoc_policy as assoc
    from vlfm.mapping.openfusion import state, slam
    from ch4_sector_live import install as register, shot_data
    from ch4_single_env import digest
    import ch4_batch_input_repair as size
    from functools import partial

    if any(os.getenv(k) for k in ['CH4_INITIAL_FORK','CH4_PILOT_QWEN_CACHE','CH4_OA_PREFIX','CH4_OA_GLOBAL_ROUNDS']):
        raise RuntimeError('live run only')
    if os.environ['CH4_FRAMING'] != 'stable_route':
        raise ValueError('wrong framing mode')
    cap = int(os.getenv('CH4_INITIAL_CAPACITY', '50000000'))
    if cap != 50000000:
        assert cap >= 1000000 and digest(Path(state.__file__)) == '155adc88e717ccaec7e48c934a1b1749956bfe991b6d8e7b0d28c3934fd48880'
        state.o3c = Core(state.o3c, cap)
    if os.getenv('CH4_SAM2_GPU'):
        slam.SAM = SplitSAM
    if os.getenv('CH4_SAM2_BATCH'):
        if os.getenv('CH4_SAM2_GPU'):
            raise ValueError('microbatching only in process')
        from ultralytics.models.sam.predict import SAM2Predictor
        original = SAM2Predictor.generate
        batch = int(os.environ['CH4_SAM2_BATCH'])
        if batch not in (16,32):
            raise ValueError('unknown microbatch')

        def chunked(self, im, *args, **kwargs):
            if args or 'points_batch_size' in kwargs:
                raise ValueError('SAM2 call changed')
            import time
            import gc
            start = time.monotonic()
            while True:
                try:
                    return original(self, im, points_batch_size=batch, **kwargs)
                except torch.cuda.OutOfMemoryError:
                    if time.monotonic()-start > 600:
                        raise
                gc.collect()
                torch.cuda.empty_cache()
                print('SAM2 retry on same input, free bytes',torch.cuda.mem_get_info()[0],flush=True)
                time.sleep(10)
        SAM2Predictor.generate = chunked
    size.call = partial(size.call, timeout=780)
    assoc.live.call = partial(assoc.live.call, timeout=780)
    write(dst/'birth.json', dict(backend='BeliefMapNav', control='live_from_reset',
        budget=96, parameters={k:os.getenv(k) for k in ['CH4_SAM2_GPU','CH4_OA_GPU','CH4_FRAMING',
        'CH4_GLOBAL_VOXEL_M','CUDA_VISIBLE_DEVICES','PYTORCH_CUDA_ALLOC_CONF','CH4_SAM2_BATCH']},
        sam2=digest(Path(os.environ['BELIEFMAPNAV_SAM2_WEIGHTS'])), initial_capacity=cap,
        sources={p.name:digest(p) for p in Path(__file__).parent.glob('ch4_*.py')}))

    base = controller_type or assoc.Controller

    class Online(base):
        def observe(self, i):
            if self.net is None and os.getenv('CH4_OA_GPU') == 'auto':
                import time
                before = time.monotonic()
                while True:
                    free = subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                        '--format=csv,noheader,nounits'], text=True)
                    free = list(map(int,free.split()))
                    policy_gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
                    best = max((j for j in range(len(free)) if j != policy_gpu), key=lambda j: free[j])
                    if free[best] >= 2400:
                        os.environ['CH4_OA_GPU'] = str(best)
                        self.log('orientation_device',gpu=best, free=free, wait_s=time.monotonic()-before)
                        break
                    if time.monotonic()-before > 480:
                        raise RuntimeError('orientation out of headroom')
                    time.sleep(5)
            return super().observe(i)

        def plan_round(self):
            self.available = min(self.available, 96)
            self.authorized = False
            self.accepted = None
            super().plan_round()
            self.log('round', start=self.begin, budget=self.available, rid=self.round, track=self.track)

        def finish(self, reason):
            if reason == 'semantic_negative':
                if getattr(self,'review_guard',False):
                    self.log('object_rejected',**self.object_memory.reject(self.track,self.t,self.target))
                else:
                    self.negative.append((self.g['center'].copy(), self.t))
            self.authorized = False
            self.accepted = None
            return super().finish(reason)

        def step(self, p, obs):
            result = super().step(p, obs)
            st = p.slam.point_state
            tables = [(m.size(),m.capacity()) for m in (st.conf_hash_map,st.hash_scale_score)]
            if any(n >= c or c != cap for n,c in tables):
                raise RuntimeError('unexpected table growth')
            self.log('allocation', maps=tables, cuda_peak=torch.cuda.max_memory_allocated(),
                     reserved=torch.cuda.memory_reserved())
            if result is not None and int(result.item()) == 0:
                if not self.authorized or self.phase != 'dock' or not p._called_stop:
                    raise RuntimeError('unexpected active stop')
                (self.dst/'stop.png').write_bytes(shot_data(self.rgb))
                pos,axes,depth = self.frames[-1]
                np.savez_compressed(self.dst/'stop_inputs.npz', pose=pos, axes=axes, depth=depth,
                                    historical=self.points, shared=self.shared, f=self.f)
            return result

    register(dst, controller_type=Online)


if __name__ == '__main__':
    mask_worker()
