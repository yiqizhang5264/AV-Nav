from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_evidence as ev


def camera(offset=0., x=2.):
    m=np.zeros((480,640),bool)
    m[150:330,210:430]=True
    return dict(pose=np.array([0.,offset,.88]),
                axes=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]),
                depth=np.full(m.shape,x),mask=m,f=388.)


def budget(v, rounds=3, track='obj'):
    return ev.Budget(track,{(2,0)},np.array([2.,0.]),np.zeros(2),10,rounds,
                     (ev.compress(ev.spatial.photo_cloud(v)[0]),))


class TestContinuity(unittest.TestCase):
    def resolve(self,ledger,v,source=(),gap=.8,t=40):
        return ev.resolve(ledger,dict(associated_boxes=source,center=[2.,gap]),v,[0.,2.],t)[:2]

    def test_same_pose_not_a_new_review(self):
        v=camera()
        b=budget(v)
        track,reason=self.resolve({'a':b},v)
        self.assertIs(track,b)
        self.assertEqual(reason,'round_limit')
        self.assertEqual(ev.policy.gate(dict(A=v,B=v))[0]['status'],'insufficient')

    def test_weak_or_contradictory_link_does_not_inherit(self):
        b=budget(camera())
        for q in (camera(x=2.7),None):
            self.assertEqual(self.resolve({'a':b},q,gap=.2),(None,'uncertain_identity'))
            self.assertEqual(self.resolve({'a':b},q,source=[(2,0)]),(None,'uncertain_identity'))
        self.assertEqual(self.resolve({'a':b},camera(2.)),(None,None))

    def test_conflicting_identifiers(self):
        a=budget(camera())
        d=budget(camera(4.),track='other')
        d.boxes={(3,1)}
        self.assertEqual(self.resolve({'a':a,'b':d},camera(),[(3,1)]),(None,'ambiguous_history'))

    def test_resume_requires_baseline(self):
        v=camera()
        a=budget(v,2)
        self.assertEqual(self.resolve({'a':a},v,t=12)[1],'no_new_baseline')
        self.assertEqual(self.resolve({'a':a},v),(a,None))
        self.assertEqual(self.resolve({},v),(None,None))


class TestContainment(unittest.TestCase):
    def setUp(self):
        self.a=camera()
        self.b=camera(.30)
        self.h=ev.compress(ev.spatial.photo_cloud(self.a)[0])
        self.g=dict(center=np.array([2.,0.]),size=[3.8,.2,.8],front=[1.,0.],tangent=[0.,1.],
                    height=.88,bottom_z_m=.4,focal=388.)

    def test_partial_box_but_full_measurements(self):
        why,info=ev.surface_check(self.g,self.h,dict(A=self.a,B=self.b))
        self.assertIsNone(why)
        self.assertGreater(max(info['A']['overrun_px']),0)
        self.assertEqual(info['A']['box'],[210,150,430,330])
        self.assertEqual(ev.policy.gate(dict(A=self.a,B=self.b))[0]['status'],'linked')

    def test_geometric_vetoes(self):
        def check():
            return ev.surface_check(self.g,self.h,dict(A=self.a,B=self.b))[0]
        self.a['raw_mask']=self.a['mask'].copy()
        self.a['raw_mask'][0,250]=True
        self.assertEqual(check(),'observed_truncation')
        del self.a['raw_mask']
        self.a['depth'][180,209]=0
        self.assertEqual(check(),'unknown_boundary')
        self.a['depth'][180,209]=2.
        self.a['depth'][180,222]=5.
        self.assertEqual(check(),'unknown_surface')
        self.a['depth'][180,222]=2.
        self.h=np.vstack((self.h,[2.,3.,.75]))
        self.assertEqual(check(),'measured_truncation')
        self.h=self.h[:-1]
        self.g['size'][1]=3.5
        self.assertEqual(check(),'invalid_projected_depth')

    def test_other_object_or_single_camera(self):
        self.assertEqual(ev.surface_check(self.g,self.h,dict(A=self.a))[0],'insufficient_views')
        self.assertEqual(ev.surface_check(self.g,self.h+.25,dict(A=self.a,B=self.b))[0],
                         'unlinked_history')


if __name__=='__main__':
    unittest.main()
