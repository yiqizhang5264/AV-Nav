import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_room4_priority as dispatch


class Priority(unittest.TestCase):
    def test_pending_and_running(self):
        for d in (0,2):
            self.assertIsNone(dispatch.permits(d,11520,15360,0,[('idle',0,0)],False))
            self.assertIsNone(dispatch.permits(d,11520,10243,5117,[('idle',0,0)],False))
            self.assertTrue(dispatch.permits(d,11520,10242,5117,[('idle',0,0)],False))
            self.assertTrue(dispatch.permits(d,11520,15600,0,[('idle',0,0)],True))
            self.assertTrue(dispatch.permits(d,11520,16384,0,[('idle',0,0)],False))

    def test_no_credit_for_unverified_worker(self):
        self.assertTrue(dispatch.permits(0,5120,12550,0,[('running',10240,0)],False))
        self.assertIsNone(dispatch.permits(0,5120,12550,0,[('running',10240,3164)],False))
        self.assertTrue(dispatch.permits(0,11520,15360,0,[('running',10240,3164)],False))
        self.assertIsNone(dispatch.permits(0,11520,20480,0,[('running',10240,3164)],False))
        self.assertTrue(dispatch.permits(0,5120,16000,0,[('stale',0,0)],False))

    def test_second_worker_restart(self):
        mains=[('running',10240,3300),('running',16384,2800)]
        self.assertTrue(dispatch.permits(1,6400,16650,0,mains,False))
        self.assertIsNone(dispatch.permits(1,6400,21000,0,mains,False))
        self.assertTrue(dispatch.permits(1,6400,14000,6000,mains,False))
        self.assertTrue(dispatch.permits(1,6400,14000,7000,mains,True))

    def test_spikes_and_sustained_power(self):
        self.assertFalse(dispatch.qualified([[1,2]]*8))
        self.assertFalse(dispatch.qualified([[1,2]]*8+[[95,1]]))
        self.assertFalse(dispatch.qualified([[85,3]]*8+[[2,3]]))
        self.assertTrue(dispatch.qualified([[0,10]]*9))
