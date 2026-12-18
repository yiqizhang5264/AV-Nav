"""Transfer a binary support image between two pinhole sensors with the same optical centre."""
import numpy as np


def warped_support(mask,actions):
    """Back-project destination pixels. Actions are 30 deg yaw followed by pitch, at most one of each."""
    if not set(actions)<=set((2,3,4,5)) or len(set(actions)&{2,3})>1 or len(set(actions)&{4,5})>1:
        raise ValueError('non-probe action sequence')
    yaw=np.deg2rad(30*((3 in actions)-(2 in actions)))
    pitch=np.deg2rad(30*((5 in actions)-(4 in actions)))
    f=320/np.tan(np.deg2rad(79/2))
    x=(np.arange(640)+.5-320)/f
    y=(np.arange(480)[:,None]+.5-240)/f
    sy,cy=np.sin(yaw),np.cos(yaw)
    sp,cp=np.sin(pitch),np.cos(pitch)
    zz=cp-sp*y
    den=cy*zz-sy*x
    iu=np.floor(f*(cy*x+sy*zz)/den+320).astype(int)
    iv=np.floor(f*(cp*y+sp)/den+240).astype(int)
    ok=(den>0)&(iu>=0)&(iu<640)&(iv>=0)&(iv<480)
    result=np.zeros_like(mask,dtype=bool)
    result[ok]=mask[iv[ok],iu[ok]]
    return result
