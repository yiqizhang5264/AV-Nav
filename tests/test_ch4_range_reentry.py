from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"research/chapter4"))
from ray_relay_evaluate import measure
from ray_relay_observable import score
from ray_tail_calibration import distribution, project_depth
from ray_tail_reanalysis import inspect_rays
from range_source_identity import equal_area_saturation
from range_realized_views import end_projection
from range_owner_predict import kernel
from range_owner_evaluate import weight_metrics
from range_action_bound import attainable
from range_cost_envelope import sweep
from strive_corridor_control import view as corridor_view,choose as corridor_choice
from scipy.spatial.transform import Rotation


class TestCensoredSurfaces(unittest.TestCase):
    def test_one_native_step_cannot_reenter_guarded_range(self):
        x = np.array([[320], [320]])
        y = np.array([[240], [240]])
        z = np.array([[5], [np.nextafter(5., np.inf)]])
        self.assertEqual(score(x, y, z, .25).ravel().tolist(), [True, False])

    def test_forward_observation_reprojects_past_saturation(self):
        normalized = np.ones((480, 640), dtype=np.float32)
        normalized[240, 320] = (4.25-.5)/4.5
        source = np.zeros_like(normalized, dtype=bool)
        source[240, 320:322] = True
        distances = project_depth(normalized, [{"action": 1, "moved_m": 1.}], source)
        self.assertAlmostEqual(distances[0], 5.25, places=5)
        self.assertTrue(np.isinf(distances[1]))

    def test_disjoint_instance_not_a_reliable_surface(self):
        branch = dict(commands=[], motions=[], achieved=True,
                      detections=[dict(confidence=.9, gt=[dict(instance=1, mask_iou=.7)])],
                      near_surface=dict(eroded_pixels=120, measurable_pixels=120,
                                        legal_measurable_pixels={"2": 120}))
        self.assertFalse(measure(branch, 1, "legal")["direct_same"])
        branch["near_surface"]["legal_measurable_pixels"] = {"1": 100}
        self.assertTrue(measure(branch, 1, "legal")["strong_direct_same"])

    def test_known_range_is_excluded_from_saturated_cohort(self):
        depths = np.ones((480, 640), dtype=np.float32)
        depths[230:250, 310:330] = 5.6
        mask = np.zeros_like(depths, dtype=bool)
        mask[220:260, 300:340] = True
        values, weights = distribution([.2, .1])
        row = inspect_rays(dict(depth=depths, predicted_mask=mask), values, weights)
        self.assertEqual(row["strict_pixels"], 400)
        self.assertEqual(row["forecasts"]["0.25"]["actual"], 0.)
        self.assertEqual(row["forecasts"]["1.0"]["actual"], 1.)
        self.assertAlmostEqual(float(weights.sum()), 1.)

    def test_surrounding_context_does_not_peek_inside_object(self):
        mask = np.zeros((13, 13), dtype=bool)
        mask[3:10, 3:10] = True
        inner = np.zeros_like(mask)
        inner[4:9, 4:9] = True
        near = np.where(mask, 1., .5)
        self.assertEqual(equal_area_saturation(mask, inner, near),
                         dict(equal_inside=1, outside=0, paired_pixels=25))
        self.assertEqual(equal_area_saturation(mask, inner, 1.5-near),
                         dict(equal_inside=0, outside=1, paired_pixels=25))

    def test_world_pose_reprojection_respects_native_eye_and_bearing(self):
        identity=Rotation.identity()
        args=(np.array([320]),np.array([240]),np.array([5.5]),identity,np.zeros(3))
        x,y,z,valid=end_projection(*args,identity,np.array([0.,0.,-1.]))
        self.assertTrue(valid[0])
        self.assertEqual((x[0],y[0]),(320,240))
        self.assertAlmostEqual(z[0],4.5)
        x,_,_,valid=end_projection(*args,Rotation.from_euler("y",-30,degrees=True),np.zeros(3))
        self.assertTrue(valid[0])
        self.assertLess(x[0],320)

    def test_color_anchor_must_be_distinct_from_query(self):
        lab=np.zeros((3,3,3),dtype=float)
        q=np.array([[1,1]])
        self.assertEqual(kernel(q,q,lab,2.)[0],0.)
        neighbor=np.array([[1,2]])
        self.assertGreater(kernel(q,neighbor,lab,2.)[0],.1)

    def test_untrusted_rays_are_retained_outside_precision_denominator(self):
        pos=np.array([True,False,True])
        known=np.array([True,True,False])
        vals=weight_metrics(np.array([1.,2.,7.]),pos,known)
        self.assertAlmostEqual(vals["known_precision"],1/3)
        self.assertAlmostEqual(vals["known_mass"],.3)
        self.assertAlmostEqual(vals["positive_mass"],.1)

    def test_arbitrary_weight_bound_equals_simplex_vertices(self):
        delta=np.array([-.4,.2,-.7,.35])
        cens=np.array([False,True,False,True])
        vertices=[float(np.mean(delta*np.array([1,a,1,2-a]))) for a in (0.,2.)]
        self.assertAlmostEqual(attainable(delta,cens),max(vertices))
        self.assertLessEqual(float(delta.mean()),attainable(delta,cens))

    def test_cost_envelope_recovers_region_between_distinct_price_crossings(self):
        # Points are v_hold=.25, v_go=.50 or .75. One-step go beats
        # hold below a price of 1 or 2, respectively.
        q=sweep([[.25,.25],[.5,.75]],[(),(1,)])
        self.assertAlmostEqual(q["length_t"],2/3-1/2)
        self.assertEqual(q["prices"]["0.0"],[[1],[1]])
        self.assertEqual(q["prices"]["4.0"],[[],[]])

    def test_view_framing_threshold_cannot_build_cloud_from_clipped_mask(self):
        norm=np.ones((480,640),np.float32)
        mask=np.zeros_like(norm,dtype=bool);mask[200:260,300:340]=True
        self.assertEqual(corridor_choice(mask,norm,[300,200,340,260])["reason"],"no_direct_cloud")
        pts=np.array([[-.2,-.2,3.],[.2,-.2,3.],[-.2,.2,3.],[.2,.2,3.]])
        self.assertTrue(corridor_view(pts,[290,210,350,270],4,0.)["meets"])
