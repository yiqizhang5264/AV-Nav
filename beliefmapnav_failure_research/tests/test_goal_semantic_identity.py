from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_goal_semantic_identity import instance_check


class GoalIdentityTests(unittest.TestCase):
    def check(self,name,raw,target="sofa",sid=21):
        goal=dict(object_id=sid,object_name=name,object_category=target,view_points=[])
        return instance_check(goal,target,{21:dict(category=raw),22:dict(category="couch")})

    def test_raw_scene_not_task_category_and_alias_separate(self):
        self.assertEqual(self.check("couch_21","couch")["check"],"same_normalized_instance_category")
        self.assertEqual(self.check("couch_21","sofa")["check"],"possible_common_alias")
        self.assertEqual(self.check("potted_plant_21","plant","plant")["check"],"different_instance_category")

    def test_neighbor_does_not_remap_mismatched_id(self):
        g=self.check("couch_21","trash can")
        self.assertEqual((g["check"],g["table_class"],g["nearby_id_offsets_with_same_name"]),
                         ("different_instance_category","trash can",[1]))
        self.assertEqual(self.check("couch_21","couch",sid=22)["check"],"inconsistent_dataset_goal")
        self.assertEqual(self.check("couch_23","couch",sid=23)["check"],"id_absent_in_scene_table")


if __name__=="__main__":
    unittest.main()
