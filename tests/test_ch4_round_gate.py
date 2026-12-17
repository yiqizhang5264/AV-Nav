import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from ch4_round_gate import ReviewRounds, ANGLES


class RoundTests(unittest.TestCase):
    def new(self, **options):
        return ReviewRounds((0.,0.), threshold_m=.15, **options)

    def test_stable_finishes_early(self):
        g=self.new()
        for a in ANGLES:
            g.record(a,a,(.03,0),reliable=True,valid=True)
        self.assertEqual(g.round,1)
        self.assertEqual(g.finish(ANGLES),ANGLES)

    def test_any_slot_including_last_resets(self):
        for k in range(3):
            g=self.new()
            for i in range(k+1):
                action=g.record(ANGLES[i],i,(.2 if i==k else 0,0),reliable=True,valid=True)
            self.assertEqual(action,'restart')
            self.assertEqual(g.pending,ANGLES)
            self.assertEqual(g.center,(.2,0))
            with self.assertRaises(ValueError):
                g.record(-45,0,(.2,0),reliable=True,valid=True)

    def test_drift_optional(self):
        for enabled,res in [(True,'restart'),(False,'collect')]:
            g=self.new(cumulative=enabled)
            g.record(45,1,(.09,0),reliable=True,valid=True)
            self.assertEqual(g.record(0,2,(.16,0),reliable=True,valid=True),res)

    def test_three_round_cap_and_no_mixed_images(self):
        for passed in [False,True]:
            g=self.new()
            for i in range(9):
                g.record(ANGLES[i%3],i,((i+1)//3*.4,0),reliable=True,valid=True)
            self.assertEqual(g.round,3)
            self.assertEqual(g.finish([6,7,8] if passed else [0,7,8]),(6,7,8) if passed else ())

    def test_rejected_attempts(self):
        g=self.new()
        self.assertEqual(g.record(0,1,(3,0),reliable=False,valid=False),'retry')
        self.assertEqual(g.center,(0.,0.))
        self.assertEqual(g.record(0,None,None,reliable=False,valid=False),'incomplete')

    def test_reliable_partial_measurement_is_not_vlm_image(self):
        g=self.new()
        self.assertEqual(g.record(0,1,(.2,0),reliable=True,valid=False),'restart')
        self.assertFalse(g.images)
