"""Recognize previously measured level camera views across candidate identities."""
import math


class CameraHistory:
    def __init__(self):
        self.measured = {}
        self.calibration = None

    def contains(self,floor,x,y,yaw,height):
        if self.calibration is None or height is None:
            return False
        focal,near,edge_scale = self.calibration
        # A conservative first-order bound for planar motion at the nearest
        # supported depth, evaluated at the edge of the camera field of view.
        for px,py,pyaw,pz in self.measured.get(floor,()):
            angle = abs(math.radians((yaw-pyaw+180)%360-180))
            translation = math.dist((x,y,height),(px,py,pz))
            shift = translation/near if near>0 else (0. if translation==0 else math.inf)
            if focal*edge_scale*(angle+shift)<=1.:
                return True
        return False

    def record(self,floor,x,y,yaw,height,fx,fy,near,width,height_px):
        if min(fx,fy,width,height_px)<=0 or near<0: raise ValueError("Invalid RGB-D calibration")
        current=(max(fx,fy),near,1+(width/(2*fx))**2+(height_px/(2*fy))**2)
        if self.calibration is not None and current!=self.calibration:
            self.measured.clear()
        self.calibration=current
        if not self.contains(floor,x,y,yaw,height):
            self.measured.setdefault(floor,[]).append((x,y,yaw,height))
