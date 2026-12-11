from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/chapter4"))
try:
    from stop_transfer_evaluate import performance
except ModuleNotFoundError as error:
    if error.name!="sklearn":raise
    performance=None


@unittest.skipIf(performance is None,"The historical stop model uses server scikit-learn")
class TestStopReadoutTransfer(unittest.TestCase):
    def test_misses_keep_abstentions_and_remove_unknown_truth(self):
        p=lambda z: dict(forecast={"joint/joint":z})
        data=[(p(.92),dict(joint=1)),(p(.92),dict(joint=0)),
              (p(None),dict(joint=1)),(p(.81),dict(joint=None))]
        y=performance(data,"joint/joint","joint",.8)
        self.assertEqual((y["truth_n"],y["boxed_score"],y["correct"],y["incorrect"],y["missed"]),(3,2,1,1,1))
        y=performance(data,"joint/joint","joint",.95)
        self.assertEqual((y["correct"],y["incorrect"],y["missed"]),(0,0,2))
