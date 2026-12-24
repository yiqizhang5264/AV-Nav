import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import ch4_dual3 as d


class Lending(unittest.TestCase):
    def test_keep_all_inflight(self):
        rows=[dict(episode_uid=str(i)) for i in range(10)]
        events=[]
        status=dict(workers={},pending=6,verified=0,unresolved={})
        for lane in [1,'3b',3,0,2,'1b']:
            item=dict(gpu=lane,stage='waiting_resources',physical_gpu=d.DUAL13[lane])
            if lane not in (2,'1b'):
                item.update(uid=str(len(events)),attempt=1,stage='running')
                events.append(item)
            status['workers'][str(lane)]=item
        todo,held,attempts=d.partition(rows,events,[],status,lend=True)
        self.assertEqual(todo,rows[4:])
        self.assertEqual(held,{1:'0','3b':'1',3:'2',0:'3'})
        status['workers']['1b']['stage']='starting_services'
        with self.assertRaises(ValueError):d.partition(rows,events,[],status,lend=True)

    def test_release_one_only_even_when_both_finish(self):
        for lanes in [(3,'3b'),('3b',3)]:
            with tempfile.TemporaryDirectory() as tmp:
                worker=d.Expanded.__new__(d.Expanded)
                worker.root=Path(tmp)
                worker.event=Mock()
                worker.lent=None
                worker.departed=set()
                worker.results={}
                token=worker.root/'released_gpu3.json'
                worker.offer_slot(lanes[0],'first')
                self.assertFalse(token.exists())
                for uid,lane in zip(['first','second'],lanes):
                    worker.results[uid]=dict(gpu=3,steps=500,success=0,uid=uid)
                    if uid=='first':
                        with self.assertRaises(ValueError):worker.offer_slot(lane,uid)
                    worker.departed.add(lane)
                    d.write(worker.root/f'retained_verified_{lane}.json',worker.results[uid])
                    worker.offer_slot(lane,uid)
                self.assertEqual(worker.lent,lanes[0])
                self.assertEqual(d.read(token)['uid'],'first')
                worker.event.assert_called_once()
