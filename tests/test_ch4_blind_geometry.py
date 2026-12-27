import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import ch4_blind_geometry as c

class GeometryTest(unittest.TestCase):
    def geo(self,width,angle=0):
        u=np.array([np.cos(angle),np.sin(angle)])
        v=np.array([-u[1],u[0]])
        g=dict(tangent=u,front=v,center=[0,0],size=[2,1,.6])
        prior=dict(intervals=[[1.8,2,2.5],[.9,1,1.2]],axis_reliable=True)
        x=np.array([[*(s*u*width/2+t*v/2),1]for s in [-1,1]for t in [-1,1]]*40)
        return dict(c.evidence(x,g,prior,[[*v,0,0]]),refitted=False)
    def test_invariant(self):
        self.assertTrue(np.allclose(self.geo(1.4)['spans_m'],self.geo(1.4,1.2)['spans_m']))
        self.assertEqual(self.geo(1.4)['mode']['short'],[False,False])
        self.assertEqual(self.geo(1.2)['mode']['short'],[True,False])
        self.assertEqual(self.geo(1.2)['low']['short'],[False,False])
    def test_deferral(self):
        ans=dict(category='armchair',alternative='couch',conflict='no',evidence='sufficient')
        self.assertEqual(c.decide(ans,'couch',self.geo(1))['c'],'unknown')
        self.assertEqual(c.decide(ans,'couch',self.geo(1.7))['c'],'negative')
        self.assertEqual(c.decide(ans,'chair',self.geo(1))['c'],'unknown')
        self.assertEqual(c.decide(ans,'chair',self.geo(2))['c'],'positive')
        self.assertEqual(c.decide(ans,'tv',self.geo(1))['c'],'negative')
        self.assertEqual(c.decide(dict(ans,evidence='insufficient'),'chair',self.geo(2))['c'],'unknown')
