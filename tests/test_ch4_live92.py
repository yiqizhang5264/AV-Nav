"""Queue checks without Habitat, network or user data."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_live92 as batch


class TestLiveBatch(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.row=dict(episode_uid='scene:6',target_category='chair',global_index='422',spec='0422.json',
            active_policy_sha256='active',canonical_sha256='ep',shard_sha256='shard',dataset_row_sha256='row')
        self.spec=self.root/self.row['spec']
        batch.write(self.spec,dict(scene='scene',row_index=6,category='chair',seed=100,initial_fork=None,
                    step_budget=500,canonical_episode_sha256='ep',policy_sha256='active',
                    row_sha256='row',shard_sha256='shard'))
        self.row['spec_sha256']=batch.sha(self.spec)

    def test_index_identity(self):
        with patch.object(batch,'SPECS',self.root):
            self.assertEqual(batch.check_spec(self.row),self.spec)
            for change in (dict(episode_uid='scene:422'),dict(global_index='6'),dict(spec_sha256='wrong')):
                with self.assertRaises(ValueError):
                    batch.check_spec(dict(self.row,**change))

    def test_keep_untriggered_timeout_and_wrong_stop(self):
        root=self.root
        batch.write(root/'identity.json',dict(scene='scene',row_index=6,split='val',category='chair',
                                              episode_sha256='ep',shard_sha256='shard'))
        batch.write(root/'launch.json',dict(commit='fixed',policy_sha256='active'))
        batch.write(root/'single_env.json',dict(hook='ch4_evidence:install',budget=500,seed=100,
                       voxel_m=.15,spec_sha256=self.row['spec_sha256'],sha256_episode='ep'))
        batch.write(root/'exit.json',dict(returncode=0))
        batch.write(root/'birth.json',dict(control='live_from_reset'))
        (root/'active').mkdir()
        for actions,source in [([1]*500,'budget'),([1,0],'native')]:
            (root/'prefix.jsonl').write_text(''.join(json.dumps(dict(t=i,action=a))+'\n' for i,a in enumerate(actions)))
            (root/'active/events.jsonl').write_text(''.join(json.dumps(dict(t=i,event='obs'))+'\n' for i in range(len(actions))))
            record=dict(uid='scene:6',seconds=12,steps=len(actions),actions=actions,agrees_with_native_print=True,
                executed_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
                metrics=dict(success=0,failure_reason='failed',metrics=dict(success=0,spl=0.,distance_to_goal=2.)))
            (root/'executed.json').write_text(json.dumps(record))
            res=batch.collect(root,self.row,'fixed',root,1)
            self.assertEqual((res['success'],res['triggers'],res['stop_source']),(0,0,source))
            with self.assertRaises(ValueError):
                batch.collect(root,self.row,'changed',root,1)
        def audit():
            return batch.collect(root,self.row,'fixed',root,1,expected_hook=batch.LATEST)
        with self.assertRaises(ValueError):
            audit()
        cfg=batch.read(root/'single_env.json')
        cfg.update(hook=batch.LATEST,hook_sha256='invalid')
        (root/'single_env.json').write_text(json.dumps(cfg))
        with self.assertRaises(ValueError):
            audit()
        cfg['hook_sha256']=batch.LATEST_SHA
        (root/'single_env.json').write_text(json.dumps(cfg))
        self.assertEqual(audit()['switches'],0)
        with self.assertRaises(ValueError):
            batch.collect(root,self.row,'fixed',root,1)
        with (root/'active/events.jsonl').open('a') as f:
            for ev in (dict(event='contradiction',t=0),dict(event='handback_filter',t=1,geometry='latest',kept=38),
                       dict(event='switched',t=1,t_evidence=0)):
                f.write(json.dumps(ev)+'\n')
        with self.assertRaises(ValueError):
            audit()
        (root/'active/switch_1.npz').touch()
        self.assertEqual(audit()['switch_steps'],[1])
