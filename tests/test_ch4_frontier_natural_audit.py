import json
import tempfile
import unittest
from pathlib import Path
from research.chapter4.frontier_natural_audit import compare


class TestNaturalFrontierAudit(unittest.TestCase):
    def fixture(self,folder,role):
        folder.mkdir();action=2 if role=='align' else 1
        (folder/'record.json').write_text(json.dumps(dict(arm='frontier_'+role,success=0,spl=0)))
        pre=dict(rgb='source',depth='d',gps='g',compass='a')
        p=[dict(t=0,pre=pre,action=action),dict(t=1,pre={**pre,'rgb':role},action=0)]
        trace=[dict(event='install',arm=role),dict(event='frontier',t=0,native=1,proposed=2,executed=action,scored={'yaw':90},heading=0,reason='correct_yaw',floor=0,station=[.2,0])]
        for name,rows in [('prefix.jsonl',p),('ch4_frontier.jsonl',trace),('draws.jsonl',[])]:
            (folder/name).write_text(''.join(json.dumps(row)+'\n' for row in rows))
    def test_real_change_and_next_observation_takeover(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for role in ['shadow','align']:self.fixture(root/role,role)
            r=compare(root/'shadow',root/'align');self.assertEqual(r['first_intervention'],0);self.assertEqual(r['first_actual_action_difference'],0);self.assertEqual(r['first_observation_difference'],1)
            self.assertTrue(r['all_observations_equal_through_divergent_action']);self.assertTrue(r['all_request_draws_equal_through_divergent_action']);self.assertFalse(r['align']['opportunities'][0]['next_explore']);self.assertNotIn('after_error',r['align']['opportunities'][0])
