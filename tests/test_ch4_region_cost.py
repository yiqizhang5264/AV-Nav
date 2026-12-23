import json
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from test_ch4_local_sector import room,geometry
import ch4_local_sector as local
import ch4_region_cost as region
import ch4_sector_review as review
import ch4_view_route as route
import ch4_occlusion as oc


class RegionPreference(unittest.TestCase):
    def test_soft_not_exclusive(self):
        a,b=(0.,0.),(1.,0.)
        opts={a:dict(preferred=True,travel_m=1.,clear_band_fraction=1.),
              b:dict(preferred=False,travel_m=1.,clear_band_fraction=1.)}
        def pick():
            choices=[review.Station(p,0.,1.,.1,True) for p in (b,a)]
            return review.make_plan('u','t','chair',1,1,[(0.,0.)],lambda t:1.,choices,
                                    station_rank=region.station_rank(opts)).goals[0].xy
        self.assertEqual(pick(),a)
        opts[b]['travel_m']=0.
        self.assertEqual(pick(),b)
        opts[b]['clear_band_fraction']=.2
        self.assertEqual(pick(),a)

    def test_connectivity(self):
        grid=np.zeros(local.FULL,bool)
        grid[10,10]=grid[11,11]=True
        self.assertFalse(region.path_lengths(grid,(10,10),[(11,11)]))
        grid[10,11]=True
        self.assertEqual(region.path_lengths(grid,(10,10),[(11,11)])[(11,11)],.1)

    def test_merge_cannot_choose_a_representative_inside_other_station(self):
        points=[review.Station((.2*i,0.),angle,1.,.1,True)
                for i,angle in enumerate((-30.,0.,30.))]
        plan=review.make_plan('u','t','chair',1,1,[(-30.,30.)],lambda t:1.,points,
                              station_rank=lambda q,a,r:abs(q.theta))
        self.assertEqual(plan.representatives,('A','C'))

    def test_landing_cells_inside_selected_window_only(self):
        g=geometry()
        def window(g,arcs,angles,xy,start):
            a=float(angles[0])
            return [(a,a)],(a,a,a),{}
        p,_,info=local.propose(g,room(g),[0.,0.],'x','t','chair',1,1,
                               regional=True,sector=window)
        self.assertIsNotNone(p)
        self.assertLess(len(info['landing_cells']),info['eligible'])
        for goal in p.goals:
            self.assertIn(list(route.cell(goal.xy)),info['landing_cells'])

    def test_two_regions_same_road_and_exact_start(self):
        from unittest.mock import patch
        g=geometry()
        start=np.array([.013,-.004])
        v=local._Volume(g,start)
        v.clear[:]=True
        v.floor[:]=True
        cut=np.zeros_like(v.floor)
        cut[v.n-20,:]=True
        with patch.object(local,'_doors',return_value=cut):
            free,old=v.navigation(start,start[None],{})
            again,new=v.navigation(start,start[None],{},regional=True)
        self.assertTrue(np.array_equal(free,again))
        self.assertLess(len(old),len(new))
        self.assertTrue((new==start).all(1).any())
        self.assertFalse((old[:,0]<1.).any())
        self.assertGreater(v.preferred,0)
        self.assertFalse(oc.Controller.region_priority)
        self.assertTrue(oc.RegionalController.region_priority)

    def test_integrated_and_unknown(self):
        g=geometry()
        plan,grid,info=local.propose(g,room(g),[0.,0.],'x','t','chair',1,1,regional=True)
        self.assertIsNotNone(plan,info)
        self.assertTrue(json.dumps(info,allow_nan=False))
        for goal in plan.goals:
            self.assertIn(list(route.cell(goal.xy)),info['landing_cells'])
        empty=(np.array([0.,0.,.88]),np.eye(3),np.zeros((480,640)))
        p,_,_=local.propose(g,[empty],[0.,0.],'x','t','chair',1,1,regional=True)
        self.assertIsNone(p)

    def test_measured_view_needs_both_live_check_and_map(self):
        g=geometry()
        pos=np.array([0.,0.,.88])
        axes=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        depth=np.full((480,640),1.75)
        def current():
            return region.measured_view(g,(pos,axes,depth),g['surface'],g['focal'],0.,0.,[])
        measurement=current()
        self.assertTrue(measurement['usable'])
        depth[:,:32]=0.
        self.assertFalse(current()['usable'])
        dead=(pos,axes,np.zeros_like(depth))
        p,_,info=local.propose(g,[dead],pos[:2],'x','t','chair',1,1,regional=True,measured=measurement)
        self.assertIsNone(p)
        self.assertNotIn('measured_candidate',info)
        self.assertFalse(oc.RegionalController.consider_measured)
        self.assertTrue(oc.MeasuredController.consider_measured)
