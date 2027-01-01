import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_night_floor as d
import ch4_night_evidence as e

class Audit(unittest.TestCase):
    def test_signed_polar(self):
        text='origin theta: 0.0\ncur_dis_to_goal:  1.25\nStep: 0 | Mode: navigate | Action: 1'
        o=[dict(xy=[1.,2.],yaw=90)]
        self.assertAlmostEqual(d.parse_log(text,o,[dict(action=1)])[0]['g'][1],3.25)
        with self.assertRaises(ValueError):
            d.parse_log(text,o,[dict(action=2)])
        self.assertNotIn('g',d.parse_log(text.replace('navigate','explore'),o,[dict(action=1)])[0])
    def test_not_index(self):
        s=[dict(m='look_for_downstair'),dict(m='look_up_back')]
        self.assertEqual(e.change(s,1),'index_only')
        s[0]['m']='climb_stair_initialize'
        self.assertEqual(e.change(s,1),'forced')
        s[1]['sw']=True
        self.assertEqual(e.change(s,1),'reported')
        self.assertEqual(e.stages({'t_change':[]},s),[1])
        self.assertEqual(e.stages({'t_change':[1]},[dict(m='explore'),dict(m='look_up_back')]),[])
    def test_projection(self):
        o=dict(t=1,boxes=[([295,220,345,260],.9)],yaw=0,pitch=0,xy=[0.,0.])
        _,l,h=e.xy_seen([2,0],o,1)[0]
        self.assertTrue(l<1.88<h)
        self.assertFalse(e.xy_seen([-2,0],o,1))
        self.assertFalse(e.xy_seen([2,1],o,1))
        o['pitch']=-30
        self.assertLess(e.xy_seen([2,0],o,1)[0][2],1)
    def test_no_override(self):
        self.assertFalse(e.native(dict(m='navigate',override=True)))
        self.assertFalse(e.native(dict(m='sector_native')))
        self.assertTrue(e.native(dict(m='navigate')))
