import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"/"chapter4"))
from review_bridge import decision, accepted_kind
from expanded_review_effects import method_opportunity, classify


def reviewed(key,p,y,iou=.8,oid=3):
    return dict(status="reviewed",confidence=p,request_sha256=key,parsed=y,parse_ok=True,
                best_legal_iou=iou,endpoint_legal_instance=oid,source_legal_instance=3,mask_pixels=150)


class BridgeTests(unittest.TestCase):
    def test_high_iou_and_high_detector_do_not_overrule_review(self):
        src=reviewed("a",.3,"no");end=reviewed("b",.81,"no")
        for arm in ("single_frame","repeat_then_review","repeat_two_yes"):
            self.assertEqual(decision(arm,src,end,True,True,True),("unresolved",None,{"b"}))

    def test_two_independent_weak_returns_can_trigger_but_do_not_confirm(self):
        src=reviewed("a",.35,"no");end=reviewed("b",.71,"yes")
        self.assertEqual(decision("single_frame",src,end,True,True,True),("unresolved",None,set()))
        self.assertEqual(decision("repeat_then_review",src,end,True,True,True),("accept_endpoint",end,{"b"}))
        self.assertEqual(decision("repeat_two_yes",src,end,True,True,True),("unresolved",None,{"a"}))
        self.assertEqual(decision("repeat_then_review",src,end,False,True,True),("unresolved",None,set()))
        self.assertEqual(decision("repeat_then_review",src,end,True,True,False),("unresolved",None,set()))

    def test_visible_other_instance_not_counted_as_same(self):
        src=reviewed("a",.3,"no");end=reviewed("b",.9,"yes",oid=4)
        self.assertEqual(accepted_kind(end,src),"other_legal")

    def test_existing_eligible_positive_does_not_buy_another_review(self):
        src=reviewed("a",.9,"yes");end=reviewed("b",.3,"no")
        self.assertEqual(decision("repeat_two_yes",src,end,True,True,True),("accept_source",src,{"a"}))

    def test_original_high_detector_rejected_by_qwen_can_be_reassessed(self):
        origin=dict(status="reviewed",score=.9,parse_ok=True,parsed="no")
        end=dict(status="reviewed",score=.82,parse_ok=True,parsed="yes")
        row=dict(action="already_eligible",endpoint_index=None)
        self.assertEqual(method_opportunity(row,origin,lambda idx:(end,("true",5))),
                         ("review_yes",("true",5)))
        self.assertEqual(classify(("true",4),("true",5)),"different_legal")
        origin["parsed"]="yes"
        self.assertEqual(method_opportunity(row,origin,lambda idx:[]),("source_already_accepted",None))
