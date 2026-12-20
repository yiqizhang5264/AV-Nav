import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ch4_ready_inventory import pilot


def row(scene,index,label):
    return dict(scene_id=scene,episode_uid=scene+':'+str(index),
                failure_reason='false_negative',target_category=label)


class PilotTest(unittest.TestCase):
    def test_distinct_available_scenes_and_exclusion(self):
        rows=[row('a',1,'chair'),row('b',2,'chair'),row('a',3,'bed'),row('c',4,'bed')]
        for order in [rows,rows[::-1]]:
            self.assertEqual(pilot(order,{'c:4'}),{'b:2','a:3'})

    def test_strata_can_reuse_scene_if_unavoidable(self):
        rows=[row('a',1,'chair'),row('a',2,'bed'),row('a',3,'bed')]
        rows[-1]['failure_reason']='bad_stop_true_positive'
        self.assertEqual(len(pilot(rows,set())),3)
