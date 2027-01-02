import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_retry_turn as rt


class TestTravelActions(unittest.TestCase):
    def test_turn_away_and_face_back_again(self):
        obs=dict(xy=[0.,0.],yaw=90.,pitch=0.)
        r=rt.cost(obs,[[.25,0],[.25,-.5]],dict(yaw=90.,pitch=-30.))
        self.assertEqual(r['forward'],3)
        self.assertEqual(r['direct'],4)
        self.assertEqual(r['planned'],16)

    def test_no_residual_turn_wrap(self):
        r=rt.cost(dict(xy=[0,0],yaw=-180,pitch=0),[[-.5,0]],dict(yaw=180,pitch=0))
        self.assertEqual(r['planned'],2)
        with self.assertRaises(ValueError):
            rt.cost(dict(xy=[0,0],yaw=0),[[.11,0]],{})

    def test_equal_value_abstains_and_keeps_reserve(self):
        s=dict(reserve=3,remaining=7,gain=.5,price=10)
        self.assertTrue(rt.keep(s,4))
        self.assertFalse(rt.keep(s,5))
        self.assertFalse(rt.keep(dict(s,remaining=6),4))
        self.assertFalse(rt.keep(dict(s,price=8),4))

    def test_no_looking_ahead(self):
        a=dict(t=0,event='proposal',repair=True,track='i',rid=1,plan=dict(goals=[dict(xy=[.25,0])]),
               report=dict(shots=dict(A=dict(yaw=90.,pitch=0))))
        b=dict(t=0,event='station_order',queue=['A'])
        c=dict(t=0,event='obs',yaw=90.,pitch=0,xy=[0.,0.])
        d=dict(t=0,event='route',goal=[.25,0.],points=[[.25,0.]])
        events=[a,b,c,d]
        pred=rt.score_before(events,3)
        self.assertEqual(pred['planned'],7)
        events.append(dict(t=1,event='obs',xy=[.25,0.]))
        self.assertEqual(pred,rt.score_before(events,3))
        self.assertEqual(rt.outcome(events,3,pred),'censored')
