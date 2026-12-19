"""Orientation-only live intervention, installed into the unforced sector controller."""
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys

import numpy as np
import ch4_sector_live as live
from ch4_oa_fusion import estimate, orient, weight
from oa_score import yaw

HERE = Path(__file__).resolve().parent
SITE = '/home/zyq/miniconda3/envs/ascent_nav/lib/python3.9/site-packages'


class Engine:
    def __init__(self, root, model):
        self.dst = root
        self.err = (root/'oa_stderr.log').open('xb')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ['CH4_OA_GPU'],
                   CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONPATH=SITE, HF_HUB_OFFLINE='1',
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        self.p = subprocess.Popen([sys.executable, '-uB',str(HERE/'ch4_oa_infer.py'),model],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
            env=env, cwd=HERE)
        self.meta = self.read('ready', 180)

    def read(self, field, limit):
        if not select.select([self.p.stdout], [], [], limit)[0]:
            raise TimeoutError('orientation service did not respond')
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError('orientation process closed, see oa_stderr.log')
        row = json.loads(line)
        if not row.get(field):
            raise RuntimeError(str(row))
        return row

    def run(self, key, pic):
        path = self.dst/(key+'.png')
        data = live.shot_data(pic)
        with path.open('xb') as fp:
            fp.write(data)
        self.p.stdin.write((json.dumps(dict(path=str(path), id=key))+'\n').encode())
        self.p.stdin.flush()
        row = self.read('ok', 60)
        if row['id']!=key or row['sha']!=hashlib.sha256(data).hexdigest():
            raise RuntimeError('inference crop identity mismatch')
        return row

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            self.p.wait(timeout=10)
        self.err.close()


class Controller(live.Controller):
    def __init__(self, dst):
        super().__init__(dst)
        self.arm = os.environ['CH4_OA_ARM']
        if self.arm not in ('G1','G2','G3'):
            raise ValueError('invalid intervention')
        self.net = None
        self.pending = {}
        self.results = {}
        self.evidence = {}

    def close(self):
        if self.net is not None:
            self.net.close()
        super().close()

    def log(self, event, **kw):
        # The two acquisition sites expose exact detector indices after 3-D association.
        # No exposure, evaluation or oracle record is used for input.
        super().log(event, **kw)
        if event == 'obs':
            for i, d in enumerate(self.boxes):
                a,b,c,h = box = np.rint(d['box']).astype(int).tolist()
                if c>a and h>b:
                    self.pending[self.t,i] = (dict(t=self.t, index=i, box=box, score=d['score'],
                        pose=[self.yaw,self.pitch], xy=self.xy.tolist()), self.rgb[b:h,a:c].copy())
        if event == 'trigger':
            self.evidence.setdefault(self.track,set()).update(map(tuple,kw['lineage']))
        if event == 'update' and kw['info']['updated']:
            self.evidence[self.track].add((self.t,kw['info']['index']))

    def observe(self, key):
        if key not in self.results:
            row, crop = self.pending[key]
            if self.net is None:
                model = 'v2' if self.arm=='G2' else 'v1'
                self.net = Engine(self.dst, model)
                self.log('oa_loaded', meta=self.net.meta)
            raw = self.net.run('oa_%04d_%02d'%key,crop)
            theta = yaw([raw[k] for k in ('azi','ele','roll')], row['pose'], row['box'])
            quality = weight(row['box'],row['score'],raw['flag'])
            result = dict(row,prediction=raw,yaw=theta,quality=quality)
            self.results[key] = result
            self.log('oa_prediction', observation=result, track=self.track)
        return self.results[key]

    def plan(self, repair=False):
        if not repair:
            keys = sorted(self.evidence[self.track])
            if not keys or any(k not in self.pending or k[0]>self.t for k in keys):
                raise ValueError('invalid causal image history')
            if self.arm == 'G3':
                records = [self.observe(k) for k in keys]
                fit = estimate(self.g, self.points, records)
            else:
                last = self.observe(keys[-1])
                raw = last['prediction']
                fit = dict(yaw=last['yaw'], flag=raw['flag'], defined=raw['defined'],
                           reason='top1_including_ambiguous')
            before = self.g['front_yaw_deg']
            theta = fit['yaw'] if fit['yaw'] is not None else before
            self.g = orient(self.g, theta)
            self.log('orientation', rid=self.round, method=self.arm, track=self.track,
                     source_t=keys[-1][0], keys=keys if self.arm=='G3' else [keys[-1]],
                     yaw=theta, before=before, estimate=fit)
        return super().plan(repair)


def install(dst, condition=None):
    original = live.Controller
    try:
        live.Controller = Controller
        live.install(dst, condition)
    finally:
        live.Controller = original
