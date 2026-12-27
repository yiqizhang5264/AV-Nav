import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_blind_branch import replay
from ch4_blind_control import visible
from ch4_blind_review import PROMPT

class TestBranch(unittest.TestCase):
    def record(self,early):
        v=[dict(name='instance3_r2_B_1_t234',station='B')]
        return {'meta':dict(early=early,prefix=['B','C'] if early else None,views=v,remaining=['C'] if early else [])}

    def test_active_guard(self):
        for early in [True,False]:
            r=self.record(early)
            self.assertEqual(replay(r,'positive'),'approach')
            for gate in ['negative','unknown']:
                self.assertEqual(replay(r,gate),'normal_station' if early else 'finish_semantic_'+gate)

    def test_only_one_line(self):
        source=dict(messages=[dict(content=[dict(text=PROMPT+' correspondence.'),dict(text='image metadata')])])
        x=visible(copy.deepcopy(source),'flower')
        u=x['messages'][0]['content'][0]
        self.assertEqual(u['text'].splitlines()[-1],'Navigation goal category: flower')
        u['text']=u['text'].rsplit('\n',1)[0]
        self.assertEqual(source,x)
