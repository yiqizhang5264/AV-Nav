from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_dock14_metrics as m


class Safety(unittest.TestCase):
    def flags(self, old,new,hist,stop,linked,active):
        row=dict(main_success=hist,matched='control',tier='success' if hist else 'miss')
        sample=dict(B=old,C=new,aligned_dock_fork=linked,joint_C=active,saved=5,spl_pp=1.)
        return dict(sample,**m.pair_flags(row,sample,[1,0 if stop else 3],[1] if active else []))

    def test_count(self):
        a=self.flags(1,0,1,True,True,True)
        b=self.flags(1,0,1,False,False,False)
        c=self.flags(0,1,0,True,False,False)
        d=self.flags(1,1,0,True,False,False)
        p=m.summarize([a,b,c,d],'success')
        self.assertEqual((p['loss'],p['C_failed_with_STOP'],p['lost_to_STOP'],p['fork_aligned_loss']),(2,1,1,1))
        t=m.summarize([a,b,c,d],'miss')
        self.assertEqual((t['gain'],t['changed_vs_archive'],t['fork_aligned_gain']),(1,2,0))

    def test_admission(self):
        self.assertFalse(m.allow(2,40000,0,True,[]))
        self.assertFalse(m.allow(1,32000,0,False,[]))
        self.assertFalse(m.allow(0,23000,0,True,[('waiting_resources',set(),(0,),22528,None,15)]))
        self.assertFalse(m.allow(1,19000,0,True,[]))
        self.assertFalse(m.allow(1,25000,0,True,[('running',{1},(1,),21504,None,10)]))
        self.assertTrue(m.allow(3,24000,0,True,[]))
        self.assertTrue(m.allow(0,18000,5000,True,[]))
        self.assertFalse(m.allow(0,14500,7500,True,[]))
