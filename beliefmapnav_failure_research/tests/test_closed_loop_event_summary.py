from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from summarize_closed_loop_events import gate_timeline,relation


def frame(t,mode,sid,goal,fresh=True):
    v=dict(camera=0,accepted_boxes=int(sid is not None and fresh),floor=1,rgb_sha256="b"*64)
    events=[]
    if sid is not None and fresh:
        events.extend([dict(kind="mask",source=sid,camera=0,label="chair",score=.81,mask={"binary_sha256":"a"*64}),
                       dict(kind="append",source=sid,before=0,after=50,trusted=50)])
    events.append(dict(kind="lookup",source={"source_ids":[sid]} if sid is not None else None,
                       goal=None if goal is None else [goal,0],floor=1,class_points=50 if sid else 0))
    return dict(t=t,mode=mode,action=1,views=[v],events=events)


def hit(t,goal,first,release):
    return [dict(kind="spatial_gate",t=t,goal=[goal,0],anchor_t=0,first_eligible=first,release=release,
                 eligibility="paired_new_support" if first else "no_prior",qualifies=first,sample=None,witness=None),
            dict(kind="gate_outcome",t=t,map_reset=not release)]


class EventSummaryTests(unittest.TestCase):
    def test_separates_initial_navigation_rehit_and_later_return(self):
        rows=[frame(0,"explore",1,0),frame(1,"explore",2,.3),frame(2,"navigate",3,.33),
              frame(3,"navigate",3,.33,False),frame(4,"explore",4,.81),frame(5,"navigate",5,3.)]
        events=[dict(kind="insert",t=0,goal=[0,0],floor=1),*hit(1,.3,False,False),*hit(2,.33,True,True),*hit(4,.81,False,False)]
        r=gate_timeline(rows,events)
        self.assertEqual(r["uninterrupted_navigate_steps_at_first_gate"],2)
        self.assertEqual(r["first_rehit_step"],4)
        self.assertEqual(r["pre_eligibility"]["decisions"],2)
        self.assertEqual(r["first_reentry_after_gate_or_after_its_initial_run"]["first"],5)
        self.assertEqual(r["subsequent_relation_counts"],{"different_point_in_onset_blacklist_disk":1})
        self.assertEqual(r["spatial_hits_all"][-1]["selected_sources"][0]["step"],4)

    def test_zero_trigger_reports_whole_arm_without_defining_reentry(self):
        rows=[frame(0,"explore",None,None),frame(1,"navigate",1,4.)]
        r=gate_timeline(rows,[])
        self.assertIsNone(r["first_eligible_step"])
        self.assertIsNone(r["subsequent_spatial_hits"])
        self.assertEqual(r["zero_trigger_description"],"no_blacklist_entry_inserted")
        self.assertEqual(r["pre_eligibility"]["decisions"],2)
        self.assertIsNone(r["first_reentry_after_gate_or_after_its_initial_run"])

    def test_different_source_can_be_near_and_multiple_layers_are_distinguished(self):
        q=lambda x,s,f:dict(xy=[x,0],source_ids=[s],floor=f)
        ref=q(.3,1,1); anchor=dict(xy=[0,0])
        self.assertEqual(relation(q(.35,2,1),ref,anchor)["label"],"near_onset_xy_without_shared_selected_source")
        self.assertEqual(relation(q(.35,1,1),ref,anchor)["label"],"shares_selected_segmentation_source")
        self.assertEqual(relation(q(.35,1,2),ref,anchor)["label"],"different_floor")
        self.assertEqual(relation(q(.5,2,1),ref,anchor)["label"],"rounding_ambiguous")
        self.assertEqual(relation(q(3,2,1),ref,anchor)["label"],"outside_onset_blacklist_disk")


if __name__=="__main__":
    unittest.main()
