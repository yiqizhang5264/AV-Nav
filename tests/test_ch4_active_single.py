"""Tests for a predeclared single station using only its designated photo."""
import base64
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_evidence as ev
import ch4_sector_live as live
import ch4_sector_review as review
from ch4_assoc_review import MODEL
from test_ch4_evidence import camera


def reply(verdict='positive',basis='target_parts',conflict='no'):
    value=dict(view_1='bounded object',diagnostic_features='back and seat',
               alternative='stool',limitations='base partially hidden',
               basis=basis,conflict=conflict,verdict=verdict)
    return dict(model=MODEL,choices=[dict(finish_reason='stop',message=dict(content=json.dumps(value)))])


def box(mask):
    return dict(box=[210,150,430,330],mask=mask,score=.53)


class SingleTest(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        (root/'identity.json').write_text(json.dumps(dict(scene='scene',row_index=7)))
        with patch.dict(os.environ,OPENAI_BASE_URL='http://127.0.0.1:1',BELIEFMAPNAV_LLM_MODEL=MODEL):
            c=self.c=ev.Controller(root)
        self.addCleanup(c.close)
        c.floor=object()
        c.track='object'
        c.round=1
        c.begin=c.t=10
        c.available=96
        c.target='chair'
        c.xy=np.array([0.,.30])
        c.yaw=c.pitch=0.
        c.g=dict(center=np.array([2.,0.]),size=[1.2,.4,.8],front=[1.,0.],tangent=[0.,1.],
                 height=.88,bottom_z_m=.4,focal=388.)
        source=camera(.30)
        s=self.source=source
        c.frames=[(s['pose'],s['axes'],s['depth'])]
        c.f=s['f']
        c.boxes=[box(np.zeros_like(s['mask'])),box(s['mask'])]
        c.lineage={(10,1)}
        c.points=ev.compress(ev.spatial.photo_cloud(s)[0])
        c.plan_round()
        self.anchor=c.trigger_geometry
        stations=[review.Station((i*.05,0.),i*10.,1.,.09 if i==1 else .05,True) for i in range(3)]
        p=review.make_plan(c.uid,c.track,c.target,1,10,[(0.,20.)],lambda _:1.,stations)
        self.assertEqual(p.representatives,('B',))
        with patch.object(c,'proposal',return_value=(p,None,{})),patch.object(live,'floor_route',return_value=('B',)):
            self.assertTrue(c.plan())
        c.t=14
        c.xy=np.zeros(2)
        v=self.current=camera()
        c.frames.append((v['pose'],v['axes'],v['depth']))
        c.boxes=[box(v['mask'])]
        c.points=ev.compress(np.vstack((c.points,ev.spatial.photo_cloud(v)[0])))
        c.rgb=np.zeros((480,640,3),np.uint8)
        self.png=live.shot_data(c.rgb)
        self.assertTrue(c.check_framing(dict(valid=True),{'bbox':[190,120,450,370]})['valid'])
        c.exposures=[dict(uid=c.uid,track_id=c.track,round_id=1,plan_key=p.key,
                           station='B',t=14,name='chosen',valid=True,revalidated=False,
                           designated=True,pose=[0.,0.,0.,0.],bbox=None,png=self.png,
                           rgb_sha256=review.sha(c.rgb.tobytes()))]
        c.sender=Mock(return_value=reply())
        c.dock=Mock(return_value='dock_requested')
        c.archive=Mock()

    def reject(self,reason):
        self.c.verify()
        self.assertEqual(self.c.phase,'native')
        self.c.dock.assert_not_called()
        self.assertFalse(self.c.authorized)
        lines=[json.loads(s) for s in (self.c.dst/'events.jsonl').read_bytes().splitlines()]
        self.assertEqual(lines[-1]['reason'],reason)
        if not reason.startswith(('semantic_','untrusted_')):
            self.c.sender.assert_not_called()

    def test_one_real_mask_below_native_threshold_and_only_one_png(self):
        c=self.c
        self.source['mask'][:]=False
        self.assertTrue(self.anchor.view['mask'].any())
        self.assertEqual(self.anchor.index,1)
        self.assertEqual(c.verify(),'dock_requested')
        self.assertEqual(c.accepted,(c.track,c.plan_doc.key,c.round))
        self.assertGreaterEqual(len(c.shared),24)
        c.sender.assert_called_once()
        body=json.loads(c.sender.call_args[0][0])
        self.assertEqual(body['response_format']['json_schema']['name'],'active_single')
        parts=body['messages'][0]['content']
        self.assertEqual([x['type'] for x in parts],['text','text','image_url'])
        self.assertEqual(base64.b64decode(parts[2]['image_url']['url'].split(',')[1]),self.png)
        self.assertEqual(json.loads(parts[1]['text'])['bbox'],[210,150,430,330])
        self.assertNotIn('score',json.dumps(parts[:2]))
        self.assertTrue(c.authorized)

    def test_self_history_cannot_authorize(self):
        self.c.trigger_geometry=replace(self.anchor,t=self.c.t)
        self.reject('missing_trigger_geometry')

    def test_stale_floor_rejected(self):
        self.c.floor=object()
        self.reject('missing_trigger_geometry')

    def test_missing_trigger_not_replaced_by_current_cloud(self):
        self.c.trigger_geometry=None
        self.reject('missing_trigger_geometry')

    def test_missing_current_mask(self):
        self.c.captures.clear()
        self.reject('unbound_surface')

    def test_changed_identity_with_compatible_current_cloud(self):
        h=camera(.3)
        h['mask'][:]=False
        h['mask'][150:330,60:90]=True
        self.c.trigger_geometry=replace(self.anchor,view=h)
        self.reject('unlinked_history')

    def test_repeated_pose_without_new_observation(self):
        self.c.trigger_geometry=replace(self.anchor,view=camera())
        self.reject('association_insufficient')

    def test_clipped_raw_frame(self):
        self.c.captures[14][1]['raw_mask'][1,0]=True
        self.reject('observed_truncation')

    def test_changed_plan(self):
        self.c.single_plan=None
        self.reject('unplanned_single')

    def test_cross_instance_plan_not_authorized(self):
        self.c.plan_doc=replace(self.c.plan_doc,track_id='other')
        self.reject('unplanned_single')

    def test_peripheral_matches_are_not_enough(self):
        # An adjacent sliver can match in both directions, even with full
        # depth agreement. Either direction out of alignment must veto.
        ok=np.array([[310,230,310,230]]*30)
        edge=np.array([[212,230,212,230]]*30)
        s=dict(status='pass')
        for first,second in [(edge,ok),(ok,edge),(edge,edge)]:
            with patch.object(ev.spatial,'direction',side_effect=[(s,first),(s,second)]):
                d,_,_=ev.history_link(self.anchor,self.current)
                self.assertEqual(d['status'],'insufficient')
                self.assertEqual(d['reason'],'peripheral_overlap')
        with patch.object(ev.spatial,'direction',side_effect=[(s,edge),(s,edge)]):
            self.reject('association_insufficient')

    def test_central_gap_cannot_be_covered_by_rectangle(self):
        gap=np.array([[x,230,x,230] for x in [211,429]]*25)
        self.assertFalse(ev.image_support(self.current['mask'],{'H__A':gap,'A__H':gap})['passed'])

    def test_conflict_is_not_positive(self):
        self.c.sender.return_value=reply(conflict='yes')
        self.reject('semantic_unknown')

    def test_conflicting_basis(self):
        self.c.sender.return_value=reply(basis='other_parts')
        self.reject('semantic_unknown')

    def test_negative_and_incomplete(self):
        self.c.sender.return_value=reply('negative','other_parts')
        self.reject('semantic_negative')

    def test_invalid_model_response(self):
        self.c.sender.return_value={}
        self.reject('untrusted_model_response')

    def test_two_views_keep_original_path(self):
        c=self.c
        a,b=camera(.3),camera()
        c.plan_doc=replace(c.plan_doc,groups=('AB','C'),representatives=('B','C'))
        g,_,views=c.correspondence({'A':a,'B':b})
        self.assertEqual(g['status'],'linked')
        self.assertEqual(set(views),{'A','B'})
        self.assertNotIn('mode',g)
