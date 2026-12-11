import unittest
from research.chapter4.camera_history import CameraHistory


class CameraHistoryTests(unittest.TestCase):
    def test_equal_camera_across_yaw_wrap(self):
        history=CameraHistory()
        history.record("0",1,2,-179.99,.88,390,390,.5,640,480)
        self.assertTrue(history.contains("0",1,2,180.01,.88))
        self.assertFalse(history.contains("1",1,2,180.01,.88))
        self.assertFalse(history.contains("0",1,2,-150,.88))
        self.assertFalse(history.contains("0",1.25,2,180.01,.88))
        self.assertFalse(history.contains("0",1,2,180.01,1.0))
    def test_missing_minimum_depth_never_licenses_translated_camera(self):
        history=CameraHistory()
        history.record("0",0,0,0,1,390,390,0.,640,480)
        self.assertTrue(history.contains("0",0,0,0,1))
        self.assertFalse(history.contains("0",0,.00001,0,1))
    def test_changed_calibration_invalidates_old_measurements(self):
        history=CameraHistory()
        history.record("0",0,0,0,1,390,390,.5,640,480)
        history.record("0",1,0,0,1,450,450,.5,640,480)
        self.assertFalse(history.contains("0",0,0,0,1))
