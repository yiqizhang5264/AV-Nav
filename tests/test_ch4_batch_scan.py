import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_batch_scan import reasons

class Gate(unittest.TestCase):
    def test_weak_and_persistent(self):
        for _ in range(4):
            self.assertEqual(reasons(.65,[50,50,106,105],[]),['below_policy'])
    def test_quality(self):
        self.assertFalse(reasons(.8,[50,50,106,105],[]))
        self.assertEqual(reasons(.91,[0,2,300,300],[]),['boundary'])
        self.assertEqual(reasons(.85,[50,50,106,105],['map_post_false']),['unresolved_cloud'])
