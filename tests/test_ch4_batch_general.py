import sys,unittest,json,base64
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_trip_geometry as tg
import ch4_final_three as review
from ch4_advisory_size import envelope

class Batch(unittest.TestCase):
    def test_elevated(self):
        g=dict(center=np.zeros(2),front_yaw_deg=0.,tangent=[0,1],front=[1,0],size=[1.2,.09,.6],bottom_z_m=.75)
        self.assertAlmostEqual(tg.corners(g)[:,2].min(),.75)
        self.assertAlmostEqual(tg.corners(g)[:,2].max(),1.35)

    def test_review(self):
        images=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(bytes([i])).decode())) for i in range(3)]
        for target in ('chair','bed','tv','potted plant','toilet','couch'):
            b,_,hashes=review.make_request('model',images,target)
            self.assertEqual(len(set(hashes)),3)
            self.assertIn(target,json.loads(b)['messages'][0]['content'][0]['text'])
            if target!='couch':self.assertNotIn('couch',b.decode())

    def test_conflict_no_label(self):
        m=dict(robust_bounds_along_tangent_front_up=[[0,0,0],[1.,.3,.5]],supported_tangent_FL=[1,0],
               front_normal_toward_camera_FL=[0,1],box_xyxy=[20,20,100,120],tangent_px_per_m=4,edge_contact_pixels={'top':0,'bottom':0},axis_reliable=True,depth_support=.9,frame='metric')
        a=dict(length_m=[.3,.4,.5],depth_m=[.1,.5,.6],height_m=[.3,.4,.6],partial=True,missing_toward='NONE',size_confidence=.6)
        q=envelope(m,a)
        self.assertTrue(np.allclose(q['size'],[1.,.5,.5]))
        self.assertEqual(q['raw_intervals'][0,2],.5)
        self.assertEqual(a['length_m'][2],.5)
