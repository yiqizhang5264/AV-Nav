"""Reconstruct the deployed RedNet stair decisions on two original-pose camera frames."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import os
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def counts(labels, mask, metadata):
    ids, pixels = np.unique(labels[mask], return_counts=True)
    instances, categories = [], Counter()
    for i, n in zip(ids, pixels):
        i, n = int(i), int(n)
        category = metadata.get(i, {}).get('category', '<unannotated>')
        categories[category] += n
        instances.append(dict(instance=i, category=category, pixels=n))
    return dict(categories=categories.most_common(), instances=sorted(instances,key=lambda x:-x['pixels']))


def run(root, captures, output):
    row, = [r for r in csv.DictReader((root/'data/episode_master_index.csv').open())
            if r['episode_uid']=='wcojb4TFT35:81']
    code = Path(row['source_root'])
    sys.path[:0] = [str(root/'scripts'),str(code/'vlfm/RedNet')]
    from RedNet_model import load_rednet
    from habitat_baselines.run import execute_exp  # baseline imports initialize original Torch backend flags
    from probe_semantic_windows import semantic_table
    from replay_full_opportunities import run_config
    _, config, provenance = run_config(Path(row['stdout_path']).with_name('stderr.log'))
    f = 'habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
    sensor = SimpleNamespace(uuid='depth', min_depth_value=config[f+'min_depth'],
                             max_depth_value=config[f+'max_depth'], normalize_depth=config[f+'normalize_depth'])
    annotations = (code/'data/scene_datasets'/row['dataset_scene_path']).with_name('wcojb4TFT35.semantic.txt')
    metadata = semantic_table(annotations)
    weights = code/'data/rednet_semmap_mp3d_40.pth'
    model = load_rednet(torch.device('cuda:0'), str(weights), resize=True)
    model.eval()
    with Path(row['stdout_path']).open() as stream:
        lines = [l for i,l in enumerate(stream,1) if int(row['stdout_start_line'])<=i<=int(row['stdout_end_line'])]
    result = dict(uid=row['episode_uid'],source_policy=digest(code/'vlfm/policy/base_objectnav_policy.py'),
                  rednet_code_sha=digest(code/'vlfm/RedNet/RedNet_model.py'), weights_sha=digest(weights),
                  annotations=str(annotations),annotations_sha=digest(annotations),dataset_sha=row['dataset_row_sha256'],
                  config=provenance, depth_normalization=vars(sensor), gpu=torch.cuda.get_device_name(0),
                  torch=torch.__version__,physical_gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
                  cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                  matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                  cudnn_benchmark=torch.backends.cudnn.benchmark,frames=[])
    if result['source_policy'] != row['policy_sha256']:
        raise ValueError('Deployed policy digest differs from historical suite')
    for t in [244,245]:
        line, = [n for n,l in enumerate(lines) if re.search(rf'\bStep: {t} \| Mode:', l)]
        match = re.search(r'Stair upper 50% points:\s*(\d+)',lines[line-1])
        if not match:
            raise ValueError(f'Stair print not aligned with step {t}')
        expected = int(match.group(1))
        snapshot = captures/f't{t}.npz'
        with np.load(snapshot,allow_pickle=False) as cap:
            rgb=cap['rgb'].copy()
            metric=cap['depth_m'].copy()
            labels=cap['semantic'].copy()
            reference_depth=cap['depth_normalized'].copy()
        original = root/'experiments/wco81_pitch_visibility_02/frames'/f'original_{t}.png'
        ref=cv2.cvtColor(cv2.imread(str(original)),cv2.COLOR_BGR2RGB)
        if not np.array_equal(ref,rgb) or rgb.shape!=(480,640,3) or labels.shape!=rgb.shape[:2]:
            raise ValueError(f'Pose or sensor shape mismatch at {t}')
        if metric.shape!=labels.shape or metric.dtype!=np.float32 or not np.isfinite(metric).all():
            raise ValueError(f'Missing calibrated metric depth at {t}')
        depth=HabitatSimDepthSensor.get_observation(sensor,{'depth':metric})
        if not np.array_equal(depth,reference_depth):
            raise ValueError(f'Historical observation normalization differs at {t}')
        with torch.inference_mode():
            prediction=model(torch.from_numpy(rgb).unsqueeze(0).float().cuda(),
                             torch.from_numpy(depth).unsqueeze(0).float().cuda())
        pred=prediction.squeeze().detach().cpu().numpy().astype(np.uint8)
        mask=pred==17
        upper=mask.copy()
        upper[mask.shape[0]//2:]=False
        n=int(upper.sum())
        out=dict(t=t,source_log_line=int(row['stdout_start_line'])+line-1,logged_upper_pixels=expected,
                 replay_upper_pixels=n,exact_count=n==expected,all_predicted_stair_pixels=int(mask.sum()),
                 capture=str(snapshot),capture_sha=digest(snapshot),rgb_sha=digest(original),
                 depth_tensor_sha=hashlib.sha256(depth.tobytes()).hexdigest(),
                 predicted_upper_truth=counts(labels,upper,metadata),predicted_all_truth=counts(labels,mask,metadata))
        result['frames'].append(out)
        if not cv2.imwrite(str(output/f'{t}_rednet.png'),pred):
            raise IOError('Could not save labels')
        overlay=rgb.copy()
        overlay[upper]=np.rint(.55*rgb[upper]+.45*np.array([255,40,20])).astype(np.uint8)
        overlay[rgb.shape[0]//2-1:rgb.shape[0]//2+1,:]=[220,220,0]
        if not cv2.imwrite(str(output/f'{t}_upper_stair_overlay.png'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR)):
            raise IOError('Could not save overlay')
    result['both_counts_matched']=all(f['exact_count'] for f in result['frames'])
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for f in result['frames']:
        print(f['t'], f['logged_upper_pixels'], f['replay_upper_pixels'], f['predicted_upper_truth']['categories'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','captures','output'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=False)
    run(args.root.resolve(),args.captures.resolve(),args.output.resolve())
