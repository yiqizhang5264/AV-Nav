import unittest
from research.chapter4.turn_audit import runs


class TurnAuditTests(unittest.TestCase):
    def test_repeated_side_starts_new_run(self):
        sequence=[2,3,2,3,3,2,3,2,1,2,3,2]
        self.assertEqual(runs([("explore",v) for v in sequence]),[[0,3],[4,7]])

    def test_crossing_modes_cannot_create_alternation(self):
        sequence=[("initialize",2),("explore",3),("explore",2),("explore",3),("navigate",2)]
        self.assertEqual(runs(sequence),[])
