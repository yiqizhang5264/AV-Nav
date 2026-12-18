import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_final_three import verify_last_round
from ch4_round_gate import ReviewRounds

class LastRoundTest(unittest.TestCase):
    def test_reject_prior_mixed_or_incomplete(self):
        r=ReviewRounds([0,0],threshold_m=.15)
        r.record(-45,'old',[.21,0],valid=True,reliable=True)
        trio=[('A',-45,'a'),('C',45,'c'),('B',0,'b')]
        for k,angle,f in trio:
            if k=='B':r.record(angle,None,None,valid=False,reliable=False)
            r.record(angle,f,r.center,valid=True,reliable=True)
        meta=dict(uid='test',round_id=2,track_id='demo')
        doc=dict(meta,views=[dict(name=f,round_id=2,station=k,nominal_angle=a) for k,a,f in trio])
        names=r.finish(['a','c','b'])
        ledger=dict(meta,events=r.log,state=r.state,certified=names)
        verify_last_round(doc,ledger)
        for k,v in [('name','old'),('station','B'),('round_id',1),('nominal_angle',0)]:
            bad=copy.deepcopy(doc)
            bad['views'][0][k]=v
            with self.assertRaises(ValueError):verify_last_round(bad,ledger)
        with self.assertRaises(ValueError):verify_last_round(doc,dict(ledger,state='incomplete'))
