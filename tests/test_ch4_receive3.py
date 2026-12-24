import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_pitch92 as p


class Receive(unittest.TestCase):
    def test_requires_release_and_headroom(self):
        x=dict(t=0,gpus={3:(24000,50)},peer_worker_ages={3:[150]},ram_gib=100,disk_gib=300,load=5)
        self.assertFalse(p.eligible(3,x))
        x['transfer']=dict(uid='s:1')
        self.assertTrue(p.eligible(3,x))
        self.assertFalse(p.eligible(3,dict(x,peer_worker_ages={3:[100,120]})))
        self.assertFalse(p.eligible(3,dict(x,gpus={3:(16639,10)})))
        self.assertTrue(p.eligible(3,dict(x,gpus={3:(16640,10)})))
        self.assertFalse(p.ready(3,dict(x,gpus={3:(17407,10)}),3))
        self.assertFalse(p.ready(3,dict(x,gpus={3:(17408,10)}),2))
        self.assertFalse(p.ready(3,dict(x,gpus={3:(17408,98)}),3))
        self.assertTrue(p.ready(3,dict(x,gpus={3:(17408,10)}),3))
        self.assertFalse(p.ready(3,dict(x,transfer=None),3))
        self.assertFalse(p.eligible(3,dict(x,peer_worker_ages={3:[10]})))

    def test_verify_receipt(self):
        for lane in (3,'3b'):
            with tempfile.TemporaryDirectory() as tmp:
                peer=Path(tmp)
                self.assertIsNone(p.transfer_proof(peer,peer))
                path=peer/f'retained_verified_{lane}.json'
                p.write(path,dict(uid='s:2',gpu=3))
                p.write(peer/f'retained_exit_{lane}.json',dict(status=0,uid='s:2'))
                p.write(peer/'progress.json',dict(workers={str(lane):dict(uid='s:2',stage='released_to_pitch')}))
                p.write(peer/'released_gpu3.json',dict(lane=lane,target=str(peer),uid='s:2',receipt=p.sha(path)))
                self.assertEqual(p.transfer_proof(peer,peer)['lane'],lane)
                path.write_text('{}')
                with self.assertRaises(ValueError):p.transfer_proof(peer,peer)
