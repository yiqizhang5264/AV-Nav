"""Isolated CPU fixture with archived detector values and the deployed filter and point selection functions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from passive_native_evidence import install


def main(root,out):
    run=Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/experiments/aa_wave1_20261203_01')
    runtime=run/'runtime'
    os.chdir(runtime)
    sys.path[:]=[str(runtime),*filter(None,json.loads((run/'arms/ep83_A0/historical_runtime.json').read_bytes())['paths'])]
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    from vlfm.policy import base_objectnav_policy as base
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.vlm.detections import ObjectDetections
    clip=Path(root)
    observations=json.loads(clip.read_bytes())['observations']
    src=[observations[str(t)]['detections'] for t in (15,16)]
    class Detector:
        def __init__(self,targets):
            self.targets=targets
            self.index=0
        def predict(self,img,caption=None):
            values=self.targets[self.index] if caption is None else []
            if caption is None:self.index+=1
            boxes=np.asarray([r['xyxy'] for r in values],np.float32).reshape(-1,4)/[640,480,640,480]
            return ObjectDetections(torch.tensor(boxes.copy(),dtype=torch.float32),
                                    torch.tensor([r['confidence'] for r in values]),['couch']*len(values),None,fmt='xyxy')
    cls=base.BaseObjectNavPolicy
    fixture_map=np.array([[2.,1.,.4,1.],[2.1,1.2,.5,1.]])
    def offline_step(agent):
        hits,_=agent._get_object_detections(None)
        if len(hits.phrases):
            agent._object_map.clouds[agent._target_object]=fixture_map.copy()
        here=np.zeros(2)
        goal=cls._get_target_object_location(agent,here)
        actual=base.rho_theta(here,0.,goal) if goal is not None else None
        agent._policy_info=dict(target_detected=goal is not None,stop_called=False,nav_goal=here)
        agent._num_steps+=1
        return dict(surviving=hits.to_json(),goal=None if goal is None else goal.tolist(),
                    rho_theta=None if actual is None else list(map(float,actual)))
    cls.act=offline_step
    out.mkdir(exist_ok=False)
    results={}
    for mode in ['native','passive']:
        obj=ObjectPointCloudMap(erosion_size=1)
        obj.reset()
        agent=SimpleNamespace(_target_object='couch|sofa',_load_yolo=True,_coco_threshold=.8,_non_coco_threshold=.4,
                              _non_coco_caption='unused mixed caption',_coco_object_detector=Detector(src),_object_detector=Detector([]),
                              _num_steps=0,mode='cpu_fixture',_object_map=obj)
        agent._get_object_detections=cls._get_object_detections.__get__(agent)
        np.random.seed(100);torch.manual_seed(100)
        undo=install(out) if mode=='passive' else lambda:None
        observed=[cls.act(agent),cls.act(agent)]
        undo()
        results[mode]=dict(rows=observed,numpy=hashlib.sha256(np.random.get_state()[1].tobytes()).hexdigest(),
                           torch_cpu=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
    events=[json.loads(l) for l in (out/'passive_native.jsonl').read_bytes().splitlines()]
    filters=[[(q['provider'],q['logits']) for q in e['target_filters']] for e in events]
    checks=dict(state=results['native']==results['passive'],
                weak_remembered=float(filters[0][0][1][0])<.8 and not results['native']['rows'][0]['surviving']['logits'],
                strong_kept=float(filters[1][0][1][0])>=.8 and bool(results['native']['rows'][1]['surviving']['logits']),
                native_branch_order=[k for k,_ in filters[0]]==['YOLO','DINO'] and [k for k,_ in filters[1]]==['YOLO'],
                candidate_used=events[1]['after_detection_candidate_xy_m']==events[1]['goals_used'][0]['actual_xy_m']==results['native']['rows'][1]['goal'])
    result=dict(checks=checks,source=str(clip),source_sha=hashlib.sha256(clip.read_bytes()).hexdigest(),original_t=[15,16],
                input_description='two archived XYXY/score measurements, native class and confidence filters; synthetic object cloud and wrapper step only, no model/simulator efficacy claim',
                normalized_boxes_size=[640,480],rows=results,filters=filters)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    if not all(checks.values()):raise RuntimeError(checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trajectory',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.trajectory,a.out)
