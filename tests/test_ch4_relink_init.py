"""Initialization retains observation provenance only; movement stays native."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_relink as r


class TestInit(unittest.TestCase):
    def setUp(self):
        c=self.c=r.Controller.__new__(r.Controller)
        p=c.policy=NS(_target_object='chair',_done_initializing=False,
           _climb_stair_over=True,_object_map=NS(has_object=lambda cat:True,clouds={}),
           _obstacle_map=NS(_look_for_downstair_flag=False),_binding_receipt={'live_ids':[1]})
        c.floor=p._obstacle_map
        c.t,c.phase,c.xy,c.yaw=7,'native',np.zeros(2),0
        c._pending_reconciliation=None
        c._last_pose=(r.owner(c),c.xy.copy(),c.yaw)
        c.candidate=r.Pending(r.owner(c),1,'abc',NS(t=6),np.zeros((31,3)))
        c.bank=[]
        c.log=lambda *a,**kw:None

    def test_pending_cannot_move_until_native_is_ready(self):
        c=self.c
        self.assertTrue(r.collecting(c))
        self.assertFalse(r.available(c))
        with patch.object(r.base.Controller,'decide',return_value=None),patch.object(c,'_binding',return_value=None) as probe:
            self.assertIsNone(c.decide())
            probe.assert_not_called()
            self.assertIsNotNone(c.candidate)
            c.policy._done_initializing=True
            c.t+=1
            self.assertFalse(r.collecting(c))
            self.assertTrue(r.available(c))
            self.assertIsNone(c.decide())
            probe.assert_called_once()
            self.assertIsNone(c.candidate)

    def test_confirmation_lost(self):
        c=self.c
        c.bank=[dict(vote='no',t=c.t)]
        with patch.object(r.base.Controller,'decide',return_value=None):
            self.assertIsNone(c.decide())
            self.assertIsNone(c.candidate)

    def test_stairs_map_change_and_other_instance_protected(self):
        c=self.c
        c.policy._climb_stair_over=False
        self.assertFalse(r.collecting(c))
        c.policy._climb_stair_over=True
        self.assertFalse(c.candidate.valid(r.owner(c),{'live_ids':[2]},c.t))
        c.floor=NS()
        self.assertFalse(c.candidate.valid(r.owner(c),{'live_ids':[1]},c.t))
