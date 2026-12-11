import unittest

from research.chapter4.instance_policy import (
    Action, Association, Cue, InstanceEvidence, MotionOption, ViewObservation,
    ViewPrediction, associate_instance, select_option,
)


def cue(frame, kind=Cue.WEAK, angle=0, distance=2, anchor=(0, 0, 0), quality=1, bearing=0):
    return ViewObservation(frame, kind, angle, quality, anchor, bearing, distance)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.track = InstanceEvidence("local-1", "chair", "floor-0")

    def test_unknown_no_negative_and_no_point(self):
        self.track.add(cue(3, Cue.UNKNOWN))
        self.assertEqual(self.track.status(), "unknown")
        self.assertIsNone(self.track.anchor())
        self.assertEqual(self.track.source_frames, (3,))
        self.track.add(cue(4, Cue.REJECT, quality=0))
        self.assertEqual(self.track.status(), "unknown")

    def test_duplicate_same_frame_idempotent_and_async_must_join(self):
        self.track.add(cue(4))
        self.track.add(cue(4))
        self.assertEqual(self.track.source_frames, (4,))
        self.assertEqual(self.track.status(), "weak")
        with self.assertRaises(ValueError):
            self.track.add(cue(4, Cue.REJECT))

    def test_angle_wrap_repetition_and_viewpoint_distance(self):
        self.track.add(cue(1, angle=358, quality=0.3))
        for frame in range(2, 16):
            self.track.add(cue(frame, angle=2))
        self.track.add(cue(16, angle=2, distance=4))
        self.track.add(cue(17, angle=2, bearing=90))
        self.assertEqual([r.frame for r in self.track.representatives()], [2, 16, 17])
        self.assertEqual(self.track.status(), "weak")

    def test_conflicting_review_persists_and_unknown_does_not_erase_depth(self):
        self.track.add(cue(1, Cue.ACCEPT))
        self.track.add(cue(2, Cue.REJECT, angle=40, anchor=(30, 0, 0)))
        self.track.add(cue(3, Cue.UNKNOWN, anchor=None))
        self.assertEqual(self.track.status(), "conflicting")
        self.assertEqual(self.track.anchor(), (0, 0, 0))

    def test_spatial_matching_reprojection_floor_and_ambiguity(self):
        self.track.add(cue(1))
        second = InstanceEvidence("local-2", "chair", "floor-0")
        second.add(cue(2, anchor=(0.2, 0, 0)))
        def associate(point, **kwargs):
            return associate_instance([self.track, second], "chair", "floor-0", point,
                                      max_distance_m=0.5, ambiguity_gap_m=0.1, **kwargs)
        self.assertEqual(associate(None), Association("unlocalized"))
        self.assertEqual(associate((0.1, 0, 0)), Association("ambiguous"))
        self.assertEqual(associate((0.1, 0, 0), reprojected_ids={"local-1"}),
                         Association("matched", "local-1"))
        self.assertEqual(associate((5, 0, 0)), Association("new"))
        self.assertEqual(associate_instance([self.track], "chair", "floor-1", (0, 0, 0), 1, .1),
                         Association("new"))


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.track = InstanceEvidence("local-1", "chair", "floor-0")
        self.approach = MotionOption("direct", Action.APPROACH, 2, True,
                                     en_route=ViewPrediction(0.24, 1))
        self.view = MotionOption("side", Action.REVIEW, 4, True, end=ViewPrediction(0.4, 1),
                                 reserve_steps=3)
        self.explore = MotionOption("frontier", Action.EXPLORE, 1, True)
        self.options = [self.view, self.approach, self.explore]

    def test_weak_compares_observations_along_direct_route(self):
        self.track.add(cue(1))
        decision = select_option(self.track, self.options, 7)
        self.assertEqual(decision.option, self.approach)
        self.assertAlmostEqual(decision.scores["direct"], .12)
        self.assertAlmostEqual(decision.scores["side"], .10)

    def test_review_gain_must_cover_action_budget_and_continuation(self):
        self.track.add(cue(1))
        options = [self.view, self.explore]
        self.assertEqual(select_option(self.track, options, 7).option, self.view)
        self.assertEqual(select_option(self.track, options, 6).option, self.explore)
        self.assertIsNone(select_option(self.track, options, 0).option)

    def test_trusted_localization_and_acceptance_enable_short_approach(self):
        self.track.add(cue(1, Cue.ACCEPT))
        cheap = MotionOption("short", Action.APPROACH, 1, True)
        decision = select_option(self.track, [cheap, self.view], 7, localization_ok=True)
        self.assertEqual(decision.option, cheap)
        self.assertEqual(decision.reason, "accepted_localized")
        self.assertEqual(select_option(self.track, [cheap, self.view], 7).option, self.view)

    def test_no_depth_supports_only_stationary_review(self):
        self.track.add(cue(1, anchor=None, distance=None, bearing=None))
        turn = MotionOption("rotate", Action.REVIEW, 1, True, end=ViewPrediction(.05, 1),
                            turn_in_place=True)
        decision = select_option(self.track, self.options + [turn], 10, localization_ok=True)
        self.assertEqual(decision.option, turn)
        self.assertNotIn("direct", decision.scores)
        self.assertNotIn("side", decision.scores)

    def test_unreachable_unknown_and_explicit_rejection(self):
        self.track.add(cue(1, Cue.ACCEPT))
        for reachable in (False, None):
            blocked = MotionOption("blocked", Action.APPROACH, 1, reachable, end=ViewPrediction(1, 1))
            decision = select_option(self.track, [blocked, self.explore], 10, localization_ok=True)
            self.assertEqual(decision.option, self.explore)
        other = InstanceEvidence("other", "chair", "floor-0")
        self.assertEqual(select_option(other, self.options, 10).option, self.explore)
        other.add(cue(1, Cue.REJECT))
        self.assertEqual(select_option(other, self.options, 10).option, self.explore)

    def test_invalid_cost_and_features(self):
        with self.assertRaises(ValueError):
            MotionOption("invalid", Action.REVIEW, 0, True)
        with self.assertRaises(ValueError):
            ViewPrediction(float("nan"), 0)


if __name__ == "__main__":
    unittest.main()
