import json
from pathlib import Path
import sys, tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_night_terminal import terminal

class TestTerminal(unittest.TestCase):
    def test_stop(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)
            (run/'worker.log').write_text('origin theta: -0.9\ncur_dis_to_goal: 0.562\nStep: 11 | Mode: navigate | Action: 0\n')
            (run/'outcome.json').write_text(json.dumps(dict(metrics=dict(metrics=dict(stop_called=True,traveled_stairs=0)))))
            self.assertTrue(terminal(run,12)['called'])
            self.assertEqual(terminal(run,12)['controller'],.562)
            with self.assertRaises(ValueError):
                terminal(run,11)
