"""Ordered early review, with the same geometry, image and semantic checks as the live hook."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import Mock,patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_sector_live as live
import ch4_sector_review as review
from ch4_birth_check import audit_prefix
import test_ch4_active_single as single
from test_ch4_evidence import camera


class TestEarlyReview(unittest.TestCase):
    def setUp(self):
        # A measured exposure with a real mask, a frozen trigger and a fake model.
        single.SingleTest.setUp(self)
        c=self.c
        self.first=c.exposures.pop()
        self.plan(('C','B','A'))
        c.reconsider_at_station=Mock(return_value=False)
        c.advance=Mock(return_value=3)
        c.cached=c.pending='old'
        c.visited={'trip':2}
        c.waypoints=['trip']

    def plan(self,order):
        c=self.c
        goals=tuple(review.Station((0.,y),t,1.,.09,True) for y,t in [(1.,-45.),(.3,0.),(0.,45.)])
        groups=('AB','C') if len(order)==2 else ('A','B','C')
        p=replace(c.plan_doc,goals=goals,groups=groups,representatives=tuple(sorted(order)))
        with patch.object(c,'proposal',return_value=(p,None,{})),patch.object(live,'floor_route',return_value=order):
            self.assertTrue(c.plan())
        self.first.update(station='C',plan_key=p.key)
        self.assertIsNone(c.single_plan)

    def events(self):
        return list(map(json.loads,(self.c.dst/'events.jsonl').read_bytes().splitlines()))

    def test_first_of_two_positive_preempts_orientation_restart(self):
        c=self.c
        self.plan(('C','B'))
        c.reconsider_at_station.return_value=True
        c.dock.return_value=0
        self.assertEqual(c.accept_station(self.first),0)
        c.reconsider_at_station.assert_not_called()
        c.advance.assert_not_called()
        self.assertEqual(c.queue,[])
        self.assertEqual(c.phase,'dock')
        self.assertTrue(c.authorized)
        self.assertEqual(c.accepted,(c.track,c.plan_doc.key,c.round))
        self.assertEqual((c.visited,c.waypoints,c.pending,c.cached),({},[],None,None))
        self.assertEqual(c.plan_doc.groups,('AB','C'))
        e=next(a for a in self.events() if a['event']=='early_confirmed')
        self.assertEqual((e['completed'],e['remaining']),(['C'],['B']))
        self.assertEqual(json.loads(c.sender.call_args.args[0])['response_format']['json_schema']['name'],'active_single')

    def test_authorized_but_no_action_must_not_restart_the_trip(self):
        c=self.c
        c.dock.return_value=None
        self.assertIsNone(c.accept_station(self.first))
        c.dock.assert_called_once()
        c.advance.assert_not_called()
        self.assertEqual(c.phase,'dock')

    def test_missing_historical_support_preserves_plan(self):
        c=self.c
        c.trigger_geometry=None
        self.assertEqual(c.accept_station(self.first),3)
        c.sender.assert_not_called()
        c.dock.assert_not_called()
        self.assertFalse(c.authorized)
        self.assertEqual(c.queue,['B','A'])
        self.assertEqual(c.exposures,[self.first])
        self.assertFalse(self.first['revalidated'])

    def test_conflict_keeps_normal_replanning(self):
        c=self.c
        c.sender.return_value=single.reply(conflict='yes')
        c.reconsider_at_station.return_value=True
        self.assertEqual(c.accept_station(self.first),3)
        self.assertEqual(c.round,2)
        self.assertFalse(c.authorized)
        c.dock.assert_not_called()
        self.assertEqual(c.exposures,[])
        self.assertEqual(c.station_order,())

    def test_malformed_response_cannot_dock(self):
        c=self.c
        c.sender.return_value={}
        self.assertEqual(c.accept_station(self.first),3)
        self.assertFalse(c.authorized)
        self.assertEqual(c.phase,'trip')
        c.dock.assert_not_called()

    def test_inconclusive_then_two_image_confirmation_before_last(self):
        c=self.c
        c.sender.return_value=single.reply('unknown','uncertain')
        self.assertEqual(c.accept_station(self.first),3)
        self.assertFalse(c.authorized)
        self.assertFalse(c.exposures[0]['revalidated'])
        self.assertEqual(c.queue,['B','A'])
        c.t=16
        second=camera(.3)
        c.rgb=c.rgb.copy()
        c.rgb[0,0]=7
        data=live.shot_data(c.rgb)
        rgb=review.sha(c.rgb.tobytes())
        c.captures[c.t]=(rgb,second)
        photo=dict(self.first,t=c.t,station='B',pose=[0.,.3,0.,0.],name='next',rgb_sha256=rgb,png=data)
        response=single.reply()
        msg=response['choices'][0]['message']
        fields=json.loads(msg['content'])
        fields.pop('basis')
        msg['content']=json.dumps(dict(fields,view_2='a second view'))
        c.sender.return_value=response
        self.assertEqual(c.accept_station(photo),'dock_requested')
        self.assertTrue(c.authorized)
        self.assertEqual(c.sender.call_count,2)
        parts=json.loads(c.sender.call_args.args[0])['messages'][0]['content']
        self.assertEqual(sum(p['type']=='image_url' for p in parts),2)
        self.assertEqual([p['station'] for p in c.exposures],['C','B'])
        self.assertEqual(c.queue,[])

    def test_prefix_cannot_skip_a_station(self):
        c=self.c
        c.queue=['B','A']
        self.assertEqual(c.assess([self.first.copy()],prefix_order=c.station_order),'invalid_active_prefix')
        c.sender.assert_not_called()
        c.dock.assert_not_called()

    def test_final_gate_still_rejects_incomplete_round(self):
        c=self.c
        c.exposures=[self.first]
        c.verify()
        c.dock.assert_not_called()
        c.sender.assert_not_called()
        self.assertEqual(c.phase,'native')

    def test_offline_audit_binds_prefix_to_real_station_sequence(self):
        c=self.c
        self.plan(('C','B'))
        c.log('exposure',name=self.first['name'],slot='C',check={'valid':True})
        c.accept_station(self.first)
        c.log('stand_check')
        events=self.events()
        # The preceding synthetic plan fixtures were never executed.
        start=max(i for i,e in enumerate(events) if e['event']=='station_order')
        req=next(e for e in events if e['event']=='review_request')
        audit_prefix(req,events[start:])
        with self.assertRaises(ValueError):
            audit_prefix(dict(req,prefix_order=['B','C']),events[start:])
