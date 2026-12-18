import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_adaptive_dock as dock
import ch4_score_frozen as score


class BatchTerminal(unittest.TestCase):
    def setUp(self):
        self.trip=dict(uid='X:13',batch=True,target='tv',fork=1,actions_sha256='commands',dataset_sha256='data')
        self.trace=[dict(t=1,action=2),dict(t=2,action=1)]
        self.dock=dict(self.trip,termination='stop',handoff_t=3,t_terminal=4,
                       rows=[dict(t=3,action=1),dict(t=4,action=0)])

    def test_input_binding_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            mask=root/'perception/mask.png'
            mask.parent.mkdir()
            mask.write_bytes(b'mask')
            doc=dict(uid='X:13',target='tv',fork=1,action_hash='commands',dataset_hash='data',
                     mask_sha256=hashlib.sha256(b'mask').hexdigest())
            (root/'input.json').write_text(json.dumps(doc))
            self.assertEqual(dock.replay_input(self.trip,root),(doc,doc,mask))
            with self.assertRaises(ValueError):
                dock.replay_input(dict(self.trip,target='chair'),root)
            mask.write_bytes(b'changed')
            with self.assertRaises(ValueError):dock.replay_input(self.trip,root)

    def test_short_original_and_fork_zero(self):
        self.assertEqual(score.replay_commands(self.trip,self.dock,self.trace,[3,0],500),[3,2,1,1,0])
        self.assertEqual(dock.replay_handoff(0,[0],[dict(t=0,action=2)],500),1)
        self.assertEqual(score.replay_commands(dict(self.trip,fork=0),dict(self.dock,fork=0),
                         [dict(t=0,action=3)]+self.trace,[0],500),[3,2,1,1,0])

    def test_empty_tail_at_limit_and_veto(self):
        end=dict(self.dock,termination='budget',t_terminal=3,rows=[])
        self.assertEqual(dock.replay_handoff(1,[3,0],self.trace,3),3)
        self.assertEqual(score.replay_commands(self.trip,end,self.trace,[3,0],3),[3,2,1])
        for term in ('revoked','body_veto'):
            end=dict(end,termination=term,rows=[dict(t=3,action=None)])
            self.assertEqual(score.replay_commands(self.trip,end,self.trace,[3,0],500),[3,2,1])

    def test_reject_unobserved_stop_and_gaps(self):
        for variant in (dict(self.dock,rows=[]),dict(self.dock,uid='other'),
                        dict(self.dock,rows=[dict(t=4,action=0)])):
            with self.assertRaises(ValueError):
                score.replay_commands(self.trip,variant,self.trace,[3,0],500)
        with self.assertRaises(ValueError):dock.replay_handoff(1,[0,1],self.trace,3)
        with self.assertRaises(ValueError):dock.replay_handoff(1,[3,0],self.trace,2)

    def test_repeated_entry_restores_paths(self):
        baseline=sys.path[:]
        def altered():
            sys.path[:]=['other']
            raise RuntimeError()
        for module in (dock,score):
            with patch.object(module,'_run',side_effect=altered):
                for _ in range(2):
                    with self.assertRaises(RuntimeError):module.main()
                    self.assertEqual(sys.path,baseline)
