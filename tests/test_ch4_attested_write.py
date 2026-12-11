import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from research.chapter4.attested_write import association, contour, install, project


class WriteTest(unittest.TestCase):
    def test_holes_and_clipping_have_no_support(self):
        a=np.tile([0.,1.,np.nan],(30,2))
        self.assertIsNone(project(a,np.ones_like(a),np.eye(4),.5,5.,30.,30.))
        self.assertFalse(association(None,None)[0])

    def test_surface_transform_and_bidirectional_overlap(self):
        raw=np.full((30,30),.5)
        mask=np.ones_like(raw)
        tf=np.eye(4)
        p=project(raw,mask,tf,.5,5.,30.,30.)
        self.assertTrue(np.allclose(p[15*30+15],[2.75,0.,0.]))
        self.assertEqual(association(p,p),(True,1.,1.))
        tf[0,3]=1.
        self.assertFalse(association(p,project(raw,mask,tf,.5,5.,30.,30.))[0])

    def exercise(self,change, verdict):
        class Det:
            def __init__(self):
                self.boxes=np.array([[.125,.125,.875,.875]])
                self.logits=[.91]
                self.phrases=['bed']
            def filter_by_conf(self,conf_thresh):
                pass
        class Sam:
            def segment_bbox(self,rgb,box):
                mask=np.zeros(rgb.shape[:2],np.uint8)
                mask[4:28,4:28]=1
                return mask
        class Review:
            def __init__(self):
                self.calls=[]
            def detection_refinement(self,image,phrase):
                self.calls.append(image.copy())
                return 'yes' if len(self.calls)==1 else verdict
        class Map:
            def __init__(self):
                self.full=False
                self.materialized=[]
            def has_object(self,name):
                return self.full
            def update_map(self,target,depth,mask,tf,lo,hi,fx,fy):
                self.materialized.append(float(tf[0,3]))
                self.full=True
        class Policy:
            _target_object='bed'
            _num_steps=0
            _cur_floor_index=0
            _use_vqa=True
            fist_detect=True
            def _reset(self):
                self._object_map=Map()
                self.openai_client=Review()
                self._mobile_sam=Sam()
            def _get_object_detections(self,rgb):
                d=Det()
                d.filter_by_conf(conf_thresh=.8)
                return d,Det()
            def _update_object_map(self,rgb,depth,tf,lo,hi,fx,fy):
                d,_=self._get_object_detections(rgb)
                mask=self._mobile_sam.segment_bbox(rgb,(d.boxes[0]*32).tolist())
                if self.fist_detect:
                    self.openai_client.detection_refinement(contour(rgb,mask),'bed')
                    self.fist_detect=False
                if self._num_steps>0:
                    self._object_map.update_map('bed',depth,mask,tf,lo,hi,fx,fy)
        deps={}
        for name,items in [
                ('policy.base_objectnav_policy',{'parse_vqa_binary_answer':lambda a:a,'BaseObjectNavPolicy':Policy}),
                ('vlm.openai_api',{'OpenAI_API':Review}),('vlm.sam',{'MobileSAMClient':Sam}),
                ('vlm.detections',{'ObjectDetections':Det}),('mapping.object_point_cloud_map',{'ObjectPointCloudMap':Map})]:
            mod=types.ModuleType(name)
            for k,v in items.items():setattr(mod,k,v)
            deps['vlfm.'+name]=mod
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,deps):
            install(Path(d),change)
            p=Policy()
            p._reset()
            for step in range(4):
                tf=np.eye(4)
                tf[0,3]=0 if step==0 else self.offset
                p._num_steps=step
                # Step1..3 intentionally identical to check actual query caching.
                p._update_object_map(np.full((32,32,3),int(step>0),np.uint8),
                                     np.full((32,32),.4),tf,.5,5.,32.,32.)
            rows=[json.loads(x) for x in (Path(d)/'ch4_attested_write.jsonl').read_text().splitlines()]
            return p._object_map.materialized, len(p.openai_client.calls),rows

    def test_same_surface_carries_once_without_extra_review(self):
        self.offset=.02
        writes,calls,rows=self.exercise(True,'no')
        self.assertEqual((len(writes),calls),(3,1))
        self.assertEqual([x['reason'] for x in rows if x['event']=='empty_write'],['measured_surface'])

    def test_unbound_surface_resubmitted_once_and_no_is_cached(self):
        self.offset=2.
        writes,calls,rows=self.exercise(True,'no')
        self.assertEqual((writes,calls),([],2))
        self.assertEqual([x['reason'] for x in rows if x['event']=='empty_write'],
                         ['current_review','exact_cached_review','exact_cached_review'])

    def test_unbound_yes_writes_and_shadow_is_transparent(self):
        self.offset=2.
        writes,calls,rows=self.exercise(True,'yes')
        self.assertEqual((len(writes),calls),(3,2))
        writes,calls,rows=self.exercise(False,'no')
        self.assertEqual((len(writes),calls),(3,1))
        self.assertEqual([x['reason'] for x in rows if x['event']=='empty_write'],['unbound'])
