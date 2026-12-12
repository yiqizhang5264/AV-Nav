import unittest

from research.chapter4.memory_pilot_followthrough import native_boxes, summarize_physical, window


class FollowthroughTests(unittest.TestCase):
    def test_box_missingness_and_native_priority(self):
        events = [dict(t=1,event="surface"),dict(t=3,event="decision",reason="current_target_box"),
                  dict(t=4,event="decision",reason="opportunity_consumed"),
                  dict(t=5,event="decision",reason="native_priority"),dict(t=6,event="release",reason="new_box")]
        self.assertEqual(native_boxes(events), {1:True,3:True,4:False,6:True})

    def test_terminal_observation_is_not_a_post_stop_camera(self):
        actions = [1,3,1,0]
        arm = dict(terminal=dict(last_t=3,legal_successful_stop=True),modes=["explore","explore","explore","navigate"],
                   boxes={2:False},prefix=[dict(t=t,action=a,pre=dict(rgb=str(t),depth=str(t))) for t,a in enumerate(actions)])
        before = window(arm,1,2)
        self.assertEqual(before["endpoint"]["t"],3)
        self.assertIsNone(before["terminal_if_executed"])
        after = window(arm,1,3)
        self.assertIsNone(after["endpoint"])
        self.assertTrue(after["terminal_if_executed"]["legal_successful_stop"])
        self.assertEqual(after["actions_executed"],[3,1,0])
        self.assertEqual(after["unknown_box_steps"],[3])

    def test_offline_identity_and_unbound_views(self):
        def frame(t, sid, count):
            return dict(t=t,rgb_bound=True,depth_bound=True,yolo_count=1,legal_pixels={sid:count},
                        image_pixels=640*480,top=dict(unique_match=sid,confidence=.91))
        frames = {"4":frame(4,"source",3060),"5":frame(5,"other",6000),
                  "6":dict(t=6,rgb_bound=False,depth_bound=True),"7":frame(7,"source",5000)}
        result=summarize_physical(frames,3,6,"source",False)
        self.assertEqual(result["first_legal_visible_at_one_percent"],5)
        self.assertEqual(result["first_strong_original_instance_mask"],4)
        self.assertEqual(result["legal_visibility_unknown_steps"],[4,6])
        self.assertEqual(result["unbound_steps"],[6])
