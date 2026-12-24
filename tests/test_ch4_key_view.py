import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ch4_key_view import Controller, key_check, route, oc, review, dock_projection
from unittest.mock import Mock, patch
from ch4_sector_live import check_shot, enough_dock_points, local
from ch4_assoc_policy import safety


class KeyViewTests(unittest.TestCase):
    def live_controller(self):
        c=Controller.__new__(Controller)
        c.phase,c.mode,c.t='trip','stable_route',40
        c.xy=np.array([1.,0.])
        c.g=dict(center=np.zeros(2),front_yaw_deg=0.)
        goals=tuple(review.Station((1.35,j),0.,1.35,.1,True) for j in (0.,1.,-1.))
        c.plan_doc=review.Plan('test','instance','chair',1,33,(-45.,0.,45.),goals,
                               ('A','B','C'),('A','B','C'))
        c.waypoints=[np.array([1.2,0.])]
        c.log=Mock()
        c.attempt=1
        c.exposures,c.invalid,c.queue=[],[],list('ABC')
        c.here_checked,c.last_forward=None,None
        c.landing_windows={'A':(np.zeros(2),0.)}
        c.saved_shots={}
        return c

    def test_near_uses_actual_pose_without_replacement(self):
        c=self.live_controller()
        c._here_ok=Mock(return_value=(True,'certified'))
        self.assertFalse(c.arrived([1.25,0.],lambda p:True))
        self.assertTrue(c.arrived([1.24,0.],lambda p:np.array_equal(p,c.xy)))
        self.assertEqual(c.attempt,1)
        self.assertEqual(c.waypoints,[])
        c._here_ok.assert_called_once_with('A')

    def test_near_still_requires_certification(self):
        c=self.live_controller()
        c._here_ok=Mock(return_value=(False,'body_or_sight'))
        self.assertFalse(c.arrived([1.18,0.],lambda p:True))

    def test_blocked_uses_here_before_more_motion(self):
        c=self.live_controller()
        old=c.plan_doc
        c._here_ok=Mock(return_value=(True,'certified'))
        c.aim_at=lambda p:dict(edge=.1)
        c.advance=Mock(return_value=5)
        self.assertEqual(c.failure('route_or_safety'),5)
        self.assertEqual(c.attempt,2)
        self.assertEqual(c.plan_doc.goals[0].xy,tuple(c.xy))
        self.assertEqual(c.plan_doc.goals[1:],old.goals[1:])
        self.assertEqual(c.plan_doc.representatives,old.representatives)
        self.assertEqual(c.queue,list('ABC'))

    def test_uncertified_or_exhausted_is_not_accepted(self):
        c=self.live_controller()
        c._here_ok=Mock(return_value=(False,'support_rays'))
        with patch.object(oc.GroundedController,'failure',return_value='fallback'):
            self.assertEqual(c.failure('route_or_safety'),'fallback')
            c.attempt=3
            self.assertEqual(c.failure('route_or_safety'),'fallback')
        c._here_ok.assert_called_once_with('A')

    def test_cannot_take_another_stations_position(self):
        c=self.live_controller()
        c.xy=np.array(c.plan_doc.goals[1].xy)
        self.assertEqual(c._here_ok('A'),(False,'reserved_for_other_station'))

    def test_short_move_masks_only_from_actual_pose(self):
        c=Controller.__new__(Controller)
        c.phase,c.mode,c.t,c.yaw='trip','stable_route',11,0.
        c.xy=np.array([.17,0.])
        c.last_forward=(10,np.zeros(2))
        c.stalled=[]
        c.log=lambda *a,**kw:None
        self.assertIsNone(c.motor([1.,0.],0.,None))
        self.assertEqual(len(c.stalled),1)
        grid=np.ones((route.N,route.N),bool)
        oc.veto_stalls(grid,c.stalled,c.xy)
        self.assertFalse(route.clear(grid,c.xy,c.xy+[.25,0.]))
        self.assertTrue(route.clear(grid,c.xy,[0.,0.]))

    def setUp(self):
        # Camera looks along world +X. Four disjoint patches lie 2 m in front.
        self.f = 400.0
        self.pose = np.array([0.0, 0.0, 0.88])
        self.axes = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        self.depth = np.full((480, 640), 2.0)
        offsets = np.r_[-80:-30:5, 35:85:5]
        x, y = np.meshgrid(offsets, offsets)
        camera = np.column_stack((x.ravel() + 0.5, y.ravel() + 0.5,
                                  np.full(x.size, self.f))) * (2.0 / self.f)
        self.points = self.pose + camera @ self.axes.T

    def check(self, expected):
        frame = self.pose, self.axes, self.depth
        result = key_check(frame, self.points, self.f)
        self.assertIs(result["valid"], expected)
        self.assertEqual(result["legacy"], check_shot(frame, self.points, self.f))
        return result["legacy"]

    def test_geometry_before_depth_for_up_and_down(self):
        for sign,action in ((-1,5),(1,4)):
            cloud=self.pose+np.tile([.75,0.,sign*.64],(80,1))
            trials,best=dock_projection(dict(legacy=cloud,shared=cloud),self.pose,0,0,self.f,30)
            self.assertEqual(trials[0]['shared']['inside'],0)
            self.assertEqual(best['action'],action)
            self.assertEqual(best['shared']['inside'],80)
            self.assertEqual(best['pitch'],sign*30)
        # A well-framed legacy cloud cannot stand in for an incompatible shared cloud.
        other=self.pose+np.tile([.75,0.,-.64],(80,1))
        self.assertIsNone(dock_projection(dict(legacy=other,shared=cloud),self.pose,0,0,self.f,30)[1])

    def test_projection_limits_and_true_depth_rejection(self):
        self.assertTrue(enough_dock_points(30,300))
        self.assertFalse(enough_dock_points(29,300))
        self.assertFalse(enough_dock_points(19,100))
        self.assertFalse(enough_dock_points(0,0))
        cloud=self.pose+np.tile([.75,0.,0.],(80,1))
        trials,best=dock_projection(dict(legacy=cloud,shared=cloud),self.pose,0,0,self.f,30)
        self.assertEqual(len(trials),1)
        self.assertIsNone(best)
        frame=self.pose,self.axes,self.depth
        self.assertFalse(safety(cloud,frame,self.f,self.pose[:2],True,0,0)['valid'])

    def test_dock_look_requires_safe_authorized_pose_then_new_frame(self):
        c=self.live_controller()
        c.policy=Mock(_pitch_angle_offset=30.,_called_stop=False)
        c.f,c.pitch,c.yaw=self.f,0.,0.
        c.xy=self.pose[:2].copy()
        c.g=dict(height=self.pose[2],center=np.array([.75,0.]))
        c.track,c.round,c.begin,c.available='instance',1,30,30
        c.accepted=(c.track,c.plan_doc.key,c.round)
        c.authorized=True
        c.local_floor=True
        c.frames=[(self.pose,self.axes,self.depth)]
        c.shared=c.points=self.pose+np.tile([.75,0.,-.64],(80,1))
        c.free=np.ones((route.N,route.N),bool)
        c.stand_grid=Mock(return_value=(c.free.copy(),np.array([c.xy])))
        c.finish=Mock(side_effect=lambda reason:reason)
        with patch.object(local,'_Volume'),patch.object(local,'_keys',return_value=([],[])):
            c.authorized=False
            self.assertEqual(c.begin_dock(),'no_joint_clearance')
            c.authorized=True
            c.stand_grid.return_value=(c.free.copy(),np.array([c.xy+.1]))
            self.assertEqual(c.dock(),'stand_not_certified')
            c.stand_grid.return_value=(c.free.copy(),np.array([c.xy]))
            c.yaw=30.
            self.assertEqual(c.dock(),3)
            c.yaw=0.
            c.available=11
            self.assertIsNone(c.dock_pitch(0.,0.))
            c.available=30
            with patch('ch4_assoc_policy.safety',side_effect=AssertionError('premature test')):
                self.assertEqual(c.dock(),5)
            self.assertFalse(c.policy._called_stop)
            self.assertIsNone(c.dock_pitch(0.,0.))
            c.t+=1
            c.pitch=-30.
            co=np.cos(np.pi/6)
            axes=self.axes@np.array([[1,0,0],[0,co,.5],[0,-.5,co]])
            c.frames.append((self.pose,axes,self.depth))
            self.assertNotEqual(c.dock(),0)
            self.assertFalse(c.policy._called_stop)
            self.depth.fill(.75*co+.64*.5)
            self.assertEqual(c.dock(),0)
            self.assertTrue(c.policy._called_stop)

    def test_unrelated_side_obstacles_and_missing_depth(self):
        self.assertTrue(self.check(True)["valid"])
        for side in (slice(0, 32), slice(608, 640)):
            for depth in (0.6, 0.0, np.nan):
                with self.subTest(side=side, depth=depth):
                    self.depth.fill(2.0)
                    self.depth[:, side] = depth
                    self.assertFalse(self.check(True)["valid"])

    def test_occluding_a_target_half_rejects_despite_global_support(self):
        for half in (np.s_[:, :320], np.s_[:, 320:], np.s_[:240, :], np.s_[240:, :]):
            with self.subTest(half=half):
                self.depth.fill(2.0)
                self.depth[half] = 1.0
                legacy = self.check(False)
                self.assertAlmostEqual(legacy["supported"], 0.5)

    def test_support_thresholds_inclusive(self):
        # Keep 2 of 10 rows above the horizontal median, 3 of 10 below.
        # Thus 20% upper support, 30% lower and 25% overall.
        self.depth[150:330, 230:410] = 3.0
        self.depth[160:170, 230:410] = 2.0
        self.depth[275:290, 230:410] = 2.0
        self.assertEqual(self.check(True)["supported"], 0.25)
        self.depth[275, 240] = 3.0
        self.assertLess(self.check(False)["supported"], 0.25)
        # Restore ample lower support but drop one upper sample below 20%.
        self.depth[275:330, 230:410] = 2.0
        self.depth[160, 240] = 3.0
        self.assertGreater(self.check(False)["supported"], 0.25)

    def test_truncation_rejects_even_with_other_patches_visible(self):
        self.points[0, 1] = 1.8
        legacy = self.check(False)
        self.assertGreater(legacy["supported"], 0.95)
        self.assertLess(legacy["in_frame"], 1.0)

    def test_missing_target_depth_rejects(self):
        for value in (0.0, np.nan):
            with self.subTest(value=value):
                self.depth[150:330, 230:410] = value
                self.assertEqual(self.check(False)["supported"], 0.0)
