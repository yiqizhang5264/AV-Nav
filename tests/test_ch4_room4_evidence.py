import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_room4_evidence import contrast, obs


class Evidence(unittest.TestCase):
    def test_hold_changes_selection_not_rank(self):
        a,b = [1.,2.],[3.,4.]
        r = dict(candidates=[dict(xy=v,yaw=0.,raw=3.) for v in [a,b]],
                 call=0,sa=[a,b],selected=a)
        stats = dict(first_pre_t=1,first_action_t=0,overlap=2)
        cmp = contrast({0:r}, {0:dict(r,selected=b)}, stats)
        self.assertEqual(cmp['first_choice_change'],0)
        self.assertNotIn('first_sa_change',cmp)
        cmp = contrast({0:r},{0:dict(r,selected=b)},dict(stats,first_pre_t=0))
        self.assertEqual(cmp['matched_choices'],0)

    def test_selection_and_movement_are_distinct(self):
        e = list(obs.E_XY)
        r = dict(event='frontier',t=0,candidates=[dict(xy=e,raw=1.,adjusted=2.,relevance=1.)],
                 native=e,selected=e,reason='agreement',sa=[e],held=False)
        path = [dict(t=0,action=1),dict(t=1,action=0)]
        z = obs.frontier([r],{0:2.,1:1.75},path,{0})
        self.assertEqual(z['selected_steps'],1)
        self.assertEqual(z['closing_forward_spans'],[])
        z = obs.frontier([r],{0:2.,1:1.75},path,set())
        self.assertEqual(z['closing_forward_spans'],[[0,0]])
