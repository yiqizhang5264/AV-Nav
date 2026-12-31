import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_joint28_audit as audit


class Cases(unittest.TestCase):
    def test_native(self):
        info=audit.scan([dict(t=1,event='obs',phase='native')])
        self.assertFalse(audit.eligible(dict(info,success=0)))
        self.assertTrue(audit.eligible(dict(info,success=1)))
        self.assertFalse(info['entered'])

    def test_veto(self):
        check=dict(points=100,pixels_supported=91,free=True,fraction=.91,approved_offset=.0,yaw_error_deg=9)
        data=[dict(t=5,event='stand_check',phase='dock',legacy=dict(check,distance=.78,valid=True),
                   shared=dict(check,distance=.90,valid=False)),
              dict(t=5,event='return_to_native',phase='dock',reason='insufficient_stop_support')]
        info=audit.scan(data)
        self.assertEqual(info['exits'][0]['reason'],'shared_distance_veto')
        self.assertTrue(audit.eligible(dict(info,success=0)))
        data[0]['shared']['fraction']=.01
        self.assertEqual(audit.scan(data)['exits'][0]['reason'],'insufficient_stop_support')

    def test_distinguish_recovery(self):
        row=dict(B=0,C=1,saved=50,spl_pp=25,aligned_dock_fork=False,joint_C=True)
        res=audit.stats([row,dict(row,B=1,C=0,saved=-10,spl_pp=-5,aligned_dock_fork=True)])
        self.assertEqual((res['rescued'],res['lost'],res['aligned_rescued'],res['aligned_lost']),(1,1,0,1))
        self.assertEqual((res['saved'],res['spl_pp']),(20,10))
        self.assertIsNone(audit.stats([])['saved'])
