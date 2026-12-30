from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_neg_cohort as s
import ch4_neg_metrics as m


def negative(t,x,track='i',rgb=None,floor=0):
    def e(k,**a):
        return dict(event=k,t=t,**a)
    return [e('obs',floor=floor),e('review_request',track=track,views=[
        dict(t=t,pose=[x,0,0,0],rgb_sha256=rgb or str(t))]),
        e('association',evidence=dict(status='linked')),e('review',verdict='negative'),
        e('dispute_pending'),e('early_deferred',reason='semantic_negative',track=track,remaining=['B']),
        e('override',phase='trip')]


class TestScreen(unittest.TestCase):
    def test_pair(self):
        a=s.screen(negative(10,0)+negative(42,.25))
        self.assertEqual((len(a),a[0]['tier'],a[0]['follow_up']),(1,'independent',1))
    def test_same_image(self):
        self.assertEqual(s.screen(negative(1,0)+negative(2,.8,rgb='1'))[0]['tier'],'shared')
    def test_near(self):
        self.assertEqual(s.screen(negative(1,0)+negative(2,.23))[0]['tier'],'near')
    def test_other(self):
        for b in [negative(2,.4,track='b'),negative(2,.4,floor=1)]:
            self.assertEqual(s.screen(negative(1,0)+b),[])
    def test_terminal(self):
        ev=negative(1,0)+negative(2,.4)[:-1]+[dict(event='return_to_native'),dict(event='override',phase='native')]
        self.assertEqual(s.screen(ev),[])
    def test_follow_up(self):
        ev=negative(1,0)+negative(2,.4)[:-1]+[dict(event='return_to_native'),dict(event='trigger',track='i',t=14),dict(event='override',phase='trip',t=14)]
        self.assertEqual(s.screen(ev)[0]['later_triggers'],[14])
    def test_totals(self):
        def row(a,b,n):
            return dict(A=a,B=b,saved=n,spl_pp=n/10,steps_A=90,steps_B=90-n,spl_A=0,spl_B=0,
                        path_saved_m=0,overrides_saved=0,call_delta=0,review_delta=0,secs_A=0,secs_B=0,
                        control_repeated=True,exit_t=[14] if a else [],aligned_exit=bool(a),fork_before_exit=False,
                        history=a,main=1,tier='independent',scope='main')
        z=m.strata([row(1,0,-50),row(0,1,10),row(1,1,25)])
        a=z['overall']
        self.assertEqual((a['rescued'],a['lost'],a['net'],a['saved'],a['spl_pp']),(1,1,0,-5,-.5))
        self.assertEqual(z['both_success']['saved'],25)
        self.assertEqual(z['no_exit']['n'],1)
        self.assertNotIn('saved',z['shared'])

