import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_dock14_spare0 import permitted,COLD,WARM


class Admission(unittest.TestCase):
    def test_headroom(self):
        self.assertFalse(permitted(COLD-1,0,True,[]))
        self.assertTrue(permitted(COLD,0,True,[]))
        self.assertFalse(permitted(WARM,6262,True,[]))
        self.assertTrue(permitted(WARM+138,6262,True,[]))
        self.assertFalse(permitted(WARM-1,7000,True,[]))
        self.assertFalse(permitted(COLD+1000,0,False,[]))

    def test_priority(self):
        running=('running',{0},(0,),22528,None,300)
        self.assertTrue(permitted(COLD,0,True,[running]))
        self.assertFalse(permitted(COLD,0,True,[running,running]))
        self.assertFalse(permitted(COLD,0,True,[running[:-1]+(160,)]))
        self.assertFalse(permitted(19500,0,True,[],True))
        self.assertFalse(permitted(23500,0,True,[('waiting_resources',set(),(0,),22528,None,100)]))
        self.assertFalse(permitted(19500,0,True,[('starting_services',{0},(0,),22528,None,1000)]))
