from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import ch4_dual3 as d


class Dual(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(episode_uid=x,baseline_success=0,baseline_spl=0.,global_index=i)
                   for i,x in enumerate('abcdefg')]
        self.events=[dict(gpu=i,stage='running',uid=u,attempt=1) for i,u in enumerate('abcd')]
        self.events.extend([dict(gpu=1,stage='verified',uid='b'),
                            dict(gpu=2,stage='infrastructure_or_audit_error',uid='c',retry=True),
                            dict(gpu=1,stage='running',uid='e',attempt=1)])
        self.workers={str(i):dict(gpu=i,stage='running',uid=u,attempt=1,run='old/'+u,t=33.)
                      for i,u in [(0,'a'),(1,'e'),(3,'d')]}
        self.workers['2']=dict(gpu=2,stage='waiting_resources')
        self.status=dict(workers=self.workers,pending=3,verified=1,unresolved={})
        self.done=[dict(uid='b',success=1,spl=.5,side_unknown_fraction=.005)]

    def test_no_repeat(self):
        pending,active,attempts=d.partition(self.rows,self.events,self.done,self.status)
        self.assertEqual([x['episode_uid'] for x in pending],list('fgc'))
        self.assertEqual(attempts['c'],1)
        self.assertEqual(active,{0:'a',3:'d',1:'e'})
        with self.assertRaises(ValueError):
            d.partition(self.rows,self.events,self.done*2,self.status)
        self.workers['3']['uid']='f'
        with self.assertRaises(ValueError):
            d.partition(self.rows,self.events,self.done,self.status)

    def test_two_slots_one_physical(self):
        with patch.object(d.b,'pair_port',side_effect=lambda pool:set(pool)):
            a,b=d.DualLane(None,3),d.DualLane(None,d.EXTRA)
            self.assertEqual(a.env['CUDA_VISIBLE_DEVICES'],b.env['CUDA_VISIBLE_DEVICES'])
            self.assertEqual(b.gpu,3)
            self.assertFalse(a.vision_base() & b.vision_base())
            self.assertGreater(d.limits(d.EXTRA,False,False),d.limits(3,False,False))
            self.assertGreater(d.limits(d.EXTRA,False,True),d.limits(d.EXTRA,False,False))

    def test_gpu1_samples(self):
        samples = [dict(t=i*3,stats=[21000,27500,70,20]) for i in range(41)]
        self.assertTrue(d.headroom(samples,121)["ready"])
        with self.assertRaises(ValueError):
            d.headroom(samples,150)
        samples[3]["stats"][0] = 17500
        self.assertFalse(d.headroom(samples,121)["ready"])
        for x in samples:
            x["stats"] = [22000,26000,98,40]
        self.assertFalse(d.headroom(samples,121)["ready"])

    def test_1b_isolation(self):
        with patch.object(d.b,"pair_port",side_effect=lambda pool:set(pool)):
            extra=d.DualLane(None,d.NEW)
            self.assertEqual(extra.gpu,1)
            self.assertEqual(extra.env["CUDA_VISIBLE_DEVICES"],"1")
            for lane in d.PHYSICAL:
                self.assertFalse(extra.vision_base() & d.DualLane(None,lane).vision_base())
            self.assertEqual(d.limits(d.NEW,False,False),18432)
            self.assertEqual(d.limits(d.NEW,True,False),12288)

    def test_dual_3_handoff(self):
        from types import SimpleNamespace
        for k,w in self.workers.items():
            w["physical_gpu"]=int(k)
            w["gpu"]=int(k)
        self.events.append(dict(gpu="3b",stage="running",uid="f",attempt=1))
        self.workers["3b"]=dict(gpu="3b",physical_gpu=3,stage="running",uid="f",attempt=1,t=35.,run="old/f")
        self.status["pending"]=2
        todo,active,attempts=d.partition(self.rows,self.events,self.done,self.status,True)
        self.assertEqual(active,{0:"a",1:"e",3:"d","3b":"f"})
        held={g:dict(event=self.workers[str(g)],child=i+10) for i,g in enumerate(active)}
        prior=[dict(uid="test:%d"%i,success=0,spl=0.) for i in range(1993)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(d.Expanded,'event'):
            batch=d.Expanded(Path(tmp),SimpleNamespace(extend_gpu1=True),None,prior,{},
                             (todo,held,attempts,self.done))
            self.assertEqual(batch.gpus,[3,1,0,2,"3b","1b"])
            self.assertEqual([r["episode_uid"] for r in batch.todo],["g","c"])
            self.assertEqual(batch.total+batch.previous["verified"],2000)
            self.assertIsNot(batch.admission[1],batch.admission[3])
        self.workers["3b"]["physical_gpu"]=1
        with self.assertRaises(ValueError):
            d.partition(self.rows,self.events,self.done,self.status,True)

    def test_retained_never_dispatched(self):
        pending,active,attempts=d.partition(self.rows,self.events,self.done,self.status)
        snapshot=(pending,{g:dict(event=self.workers[str(g)],child=10+g) for g in active},attempts,self.done)
        lookup={r['episode_uid']:r for r in self.rows}
        prior=[dict(uid='test:%d'%i,success=0,spl=0.) for i in range(1993)]
        with tempfile.TemporaryDirectory() as folder, patch.object(d.Expanded,'event'):
            batch=d.Expanded(Path(folder),None,None,prior,lookup,snapshot)
            self.assertEqual(batch.total,6)
            self.assertEqual(batch.previous['verified'],1994)
            self.assertEqual(batch.prior_attempts['c'],1)
            self.assertEqual([t['episode_uid'] for t in batch.todo],list('fgc'))

    def test_only_retire_after_all(self):
        import threading
        batch=d.Expanded.__new__(d.Expanded)
        batch.departed=set()
        batch.held={0:{},1:{},3:{}}
        batch.old_args=batch.old=None
        batch.lock=threading.Lock()
        with tempfile.TemporaryDirectory() as name, patch.object(d,'retire_dispatcher',return_value=222) as retire:
            batch.root=Path(name)
            item=dict(launch=dict(chat=name,vision=name),services={})
            batch.release(0,item)
            batch.release(1,item)
            retire.assert_not_called()
            batch.release(3,item)
            retire.assert_called_once()

    def test_retire_refuses_active_child(self):
        with patch.object(d,'supervisor',return_value=222), patch.object(d,'dedicated_monitor'), \
                patch.object(d,'children',return_value={223}),patch.object(d,'process',return_value={'state':'S'}), \
                patch.object(d.os,'kill') as kill:
            with self.assertRaises(ValueError):
                d.retire_dispatcher(None,None)
            kill.assert_not_called()

    def test_resume_after_kernel_exit(self):
        with patch.object(d,'supervisor',return_value=222),patch.object(d,'dedicated_monitor'), \
                patch.object(d,'children',return_value={223}),patch.object(d,'process',return_value={'state':'Z'}), \
                patch.object(d.signal,'SIGCONT',18,create=True),patch.object(d,'resume_monitor') as resume, \
                patch.object(d.os,'kill') as kill:
            d.retire_dispatcher(None,None)
            self.assertEqual(kill.call_count,2)
            self.assertTrue(all(c.args[0]==222 for c in kill.call_args_list))
            resume.assert_called_once()
