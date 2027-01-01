import sys
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import ch4_relink as rx


def plane(x):
    f=400.
    depth=np.full((480,640),2.,np.float32)
    mask=np.zeros_like(depth,dtype=bool)
    u=int(round(320-x*f/2))
    mask[140:340,u-100:u+100]=True
    return dict(pose=np.array([x,0,1.]),axes=np.eye(3),depth=depth,mask=mask,f=f)


class TestBridge(unittest.TestCase):
    def setUp(self):
        v=plane(0.)
        self.a=rx.ev.TriggerView('A',9,8,0,v)
        self.cloud=rx.ev.signal._reduced(rx.rec.points(v))

    def test_live_only(self):
        q=rx.Pending((1,),3,'key',self.a,self.cloud)
        self.assertTrue(q.valid((1,),dict(live_ids=[3]),9))
        for ids in ([],[4],[3,4]):
            self.assertFalse(q.valid((1,),dict(live_ids=ids),9))
        self.assertFalse(q.valid((2,),dict(live_ids=[3]),9))
        self.assertFalse(q.valid((1,),dict(live_ids=[3]),105))
        self.assertFalse(q.valid((1,),None,9))

    def test_same_view_and_small_motion(self):
        for d in (0.,.1,.20):
            xy,reason=rx.link(self.a,plane(d),self.cloud)
            self.assertIsNone(xy)
            self.assertEqual(reason['reason'],'no_new_pose')

    def test_action_quantization_keeps_two_way_geometry(self):
        for d in (.24,.25,.40):
            pts,stat=rx.link(self.a,plane(d),self.cloud)
            self.assertGreater(len(pts),24)
            self.assertEqual(stat['prior']['status'],'linked')
            self.assertTrue(stat['image_support']['passed'])
            self.assertTrue(all(x['status']=='pass' for x in stat['details'].values()))
        view=plane(.24)
        view['depth']+=.4
        self.assertIsNone(rx.link(self.a,view,self.cloud)[0])

    def test_competition_is_unresolved(self):
        a=plane(.3)
        self.assertEqual(rx.single(self.cloud,[a])[0],0)
        self.assertIsNone(rx.single(self.cloud,[a,a])[0])
        self.assertIsNone(rx.single(self.cloud,[a,None])[0])
