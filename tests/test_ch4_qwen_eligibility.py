import unittest

from research.chapter4.source_views_review import crossings, identity


class QwenEligibilityTests(unittest.TestCase):
    @staticmethod
    def box(score,obj=12,iou=.6):
        return dict(confidence=score,gt=[dict(instance=obj,mask_iou=iou)])

    def test_expanded_crossings_require_threshold_legal_identity_and_actual_reach(self):
        branch=lambda score,obj=12,achieved=True: dict(detections=[self.box(score,obj)],achieved=achieved)
        ep=dict(acquired=True,branches={
            "stay":branch(.52),"forward":branch(.85),"near":branch(.8),"far":branch(.92,14),
            "blocked":branch(.91,achieved=False),"below":branch(.799),
            "none":dict(detections=[],achieved=True)})
        self.assertEqual(crossings(ep),["near"])
        ep["branches"]["stay"]=branch(.80)
        self.assertEqual(crossings(ep),[])

    def test_no_source_or_ambiguous_source(self):
        self.assertEqual(crossings(dict(acquired=False,branches={})),[])
        source=self.box(.7,iou=.49)
        self.assertEqual(identity(source),(None,.49))
        self.assertEqual(crossings(dict(acquired=True,branches={
            "stay":dict(detections=[source]),"new":dict(detections=[self.box(.95)],achieved=True)})),[])
