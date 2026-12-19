"""Offline 2-D point coverage diagnostic. Requires the separate trip01 point measurements."""
from ch4_oa_figure import cloud_xy,read
import math
import numpy as np
import json
import argparse
from pathlib import Path


def basis(deg):
    a=math.radians(deg)
    return np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])


def covered(cloud,c,yaw,box):
    q=np.abs((cloud-np.asarray(c))@basis(yaw))
    return float((q<=np.array(box[:2])[::-1]*.5+1.e-10).all(1).mean())


def calculate(runs, data):
    cloud = cloud_xy(runs)
    yaw = data['proxy_yaw_deg']
    R = basis(yaw)
    proxy = np.percentile(cloud@R,[1,99],axis=0).mean(0)@R.T
    result=[]
    for key,row in data['arms'].items():
        for p in row['plans']:
            if p['repair']:
                continue
            c=p['center']
            a=p['yaw']
            box=p['size']
            value=covered(cloud,c,a,box)
            assert abs(value-covered(cloud,c,a+180,box))<1.e-10
            result.append(dict(arm=key,track=p['track'],t=p['t'],n=len(cloud),
                yaw_error=abs((a-yaw+180)%360-180), center_delta_m=math.dist(c,proxy),
                as_planned=value, replace_heading=covered(cloud,c,yaw,box),
                replace_center=covered(cloud,proxy,a,box),
                replace_both=covered(cloud,proxy,yaw,box)))
    p=data['arms']['G0']['plans'][0]
    sensitivity=[]
    for grid in (.01,.02,.05):
        pts=np.unique(np.rint(cloud/grid),axis=0)*grid
        for angle in (-101.76,yaw,-96.26):
            R=basis(angle)
            center=np.percentile(pts@R,[1,99],axis=0).mean(0)@R.T
            sensitivity.append(dict(grid=grid,angle=angle,n=len(pts),delta_m=math.dist(center,p['center']),
                planned=covered(pts,p['center'],p['yaw'],p['size']),
                heading=covered(pts,p['center'],angle,p['size']),
                center=covered(pts,center,p['yaw'],p['size']),both=covered(pts,center,angle,p['size'])))
    return dict(proxy_center=proxy.tolist(),proxy_yaw=yaw,grid_m=.01,projected_cells=len(cloud),
                rows=result,sensitivity=sensitivity)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('runs',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    d=calculate(a.runs,read(a.data))
    with a.output.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False)
    for r in d['rows']:
        print(r['arm'], r['t'], *(round(r[k],4) for k in ['center_delta_m','as_planned','replace_heading','replace_center','replace_both']))
