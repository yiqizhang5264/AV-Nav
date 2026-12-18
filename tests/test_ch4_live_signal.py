import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_live_signal as signal


class LiveSignalTest(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.model=signal.LiveSignal('chair',0,root.name)
        self.rgb=np.zeros((480,640,3),np.uint8)
        self.depth=np.zeros((480,640),np.float32)
        self.depth[200:290,:120]=2.2
        self.axes=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        self.frame=(np.array([0.,0.,.88]),self.axes,self.depth)
        self.box=dict(box=[0,200,120,290],score=.9,mask=self.depth>0)
        self.answer=dict(length_m=[.5,.75,1],depth_m=[.35,.45,.6],height_m=[.5,.75,1],
                         missing_toward='LOW',partial=True,size_confidence=.4,uncertainty='partial')

    def reply(self,*args):
        choice=dict(finish_reason='stop',message=dict(content=json.dumps(self.answer)))
        return dict(raw=dict(choices=[choice]))

    def run_frame(self,t=0):
        with patch.object(signal,'request',self.reply):
            return self.model.propose([self.frame],self.rgb,[self.box],t)

    def test_interior_retained_no_trigger(self):
        self.box['box']=[12,200,120,290]
        with patch.object(signal,'request')as spy:
            g,_,r=self.model.propose([self.frame],self.rgb,[self.box],0)
            self.assertIsNone(g)
            self.assertEqual(r['candidates'][0]['reason'],'interior')
            self.assertEqual(len(self.model.bank),1)
            spy.assert_not_called()

    def test_missing_or_unbacked_edge(self):
        self.depth[:,:6]=0
        with patch.object(signal,'request')as spy:
            self.model.propose([self.frame],self.rgb,[self.box],0)
            self.depth.fill(0)
            self.model.propose([self.frame],self.rgb,[self.box],1)
            spy.assert_not_called()

    def test_one_yaw_when_it_fits_no_repeated_action(self):
        g,p,r=self.run_frame()
        self.assertEqual((g,p,r['action']),(None,None,2))
        self.assertNotIn('action',self.run_frame(1)[2])

    def test_close_large_object_and_inconsistent_instance(self):
        self.depth[self.depth>0]=.9
        self.answer['length_m']=[1.5,2.3,2.6]
        g,p,r=self.run_frame()
        self.assertEqual(r['status'],'review')
        self.assertTrue(np.allclose(p[:,0],.9))
        self.assertTrue(np.all(p[:,1]>0))
        _,_,rec=self.model.update(g,p,self.frame,self.rgb,[self.box])
        self.assertTrue(rec['matched'])
        self.depth[self.depth>0]=2.
        _,p2,rec=self.model.update(g,p,self.frame,self.rgb,[self.box])
        self.assertFalse(rec['matched'])
        self.assertIs(p,p2)

    def test_episode_frame_transform(self):
        self.depth[self.depth>0]=.8
        self.answer['length_m']=[1.5,2.3,2.6]
        self.frame=(np.array([1.,2.,3.88]),np.array([[0,-1,0],[1,0,0],[0,0,1.]])@self.axes,self.depth)
        g,p,r=self.run_frame()
        self.assertEqual(r['status'],'review')
        self.assertTrue(np.allclose(p[:,1],2.8))
        self.assertTrue(np.all(p[:,0]<1))
        self.assertGreaterEqual(g['bottom_z_m'],3.-1e-6)

    def test_provenance_includes_box_slot(self):
        self.depth[self.depth>0]=.9
        self.answer['length_m']=[1.5,2.3,2.6]
        interior=dict(self.box,box=[15,200,120,290])
        self.model.propose([self.frame],self.rgb,[dict(interior,mask=np.zeros_like(self.depth)),interior],4)
        _,_,info=self.run_frame(5)
        self.assertEqual(info['candidates'][0]['associated_boxes'],[(4,1)])

    def test_prior_error_is_not_a_review(self):
        with patch.object(signal,'request',side_effect=RuntimeError('offline')):
            g,p,r=self.model.propose([self.frame],self.rgb,[self.box],0)
            self.assertEqual((g,p,r['status']),(None,None,'prior_failed'))
