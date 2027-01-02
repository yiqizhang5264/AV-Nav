"""Read the existing 382.jpg, without rerunning Habitat or modifying evidence.

Use Python 3 with numpy and cv2.  Example
    python readout_382.py [path/to/382.jpg] > reproduced.json

This is a single-frame visual audit of printed integer scores.  It does not
reconstruct floating point tensors or the SA route.  Manually read scores
serve only as starting values for a conditional glyph sweep.  Each template
is compared with the actual paired text plates, with the other labels in
place so that overprinted digits are not treated as independent observations.
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / 'trace/382.jpg'
raw = FILE.read_bytes()
a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
assert a.shape == (1000, 7733, 3)

# 02: map_utils.py draws red-looking circles before a vertical flip and RGB
# conversion.  Use red excess to locate these symbols, not the room colors.
rim = np.zeros((21, 21), np.uint8)
cv2.circle(rim, (10, 10), 5, 255, 2)
rim = np.flipud(rim).astype(np.float32)
obst = a[:, 1333:2333].astype(np.float32)
response = cv2.matchTemplate(
    obst[:, :, 2] - np.maximum(obst[:, :, 1], obst[:, :, 0]), rim, cv2.TM_CCORR_NORMED)
row, col = np.where((cv2.dilate(response, np.ones((13,13), np.uint8)) == response)
                    & (response > .60))
centers_02 = [(int(u+10), int(v+10)) for u,v in zip(col,row)]
assert len(centers_02) == 6, centers_02
# Group the nearly horizontal left and right marks by column, in that order.
centers_02[3:5] = sorted(centers_02[3:5])
centers, records = [], []
disk = np.zeros((31,31), np.uint8)
cv2.circle(disk, (15,15), 8, 255, -1)
for u,v in centers_02:
    # 05: use the center of the blue disk, not the bounding box of a JPEG
    # component. The two projections do not quantize coordinates identically.
    patch = a[v-15:v+16,4433+u-15:4433+u+16].astype(float)
    blue = patch[:,:,0] - patch[:,:,1]
    fits = [(blue[np.roll(disk, (dy,dx), (0,1)) > 0].mean(), dx,dy)
            for dx in range(-3,4) for dy in range(-3,4)]
    _,dx,dy = max(fits)
    x,y = u+dx, v+dy
    centers.append((x,y))
    # traj_visualizer.py:112-134. Position axes point upwards and to the left.
    yaw_count = {}
    for deg,du,dv in [(0,0,-7),(90,-7,0),(-90,7,0),(180,0,7)]:
        loc = a[y+dv-1:y+dv+2,4433+x+du-1:4433+x+du+2]
        yaw_count[deg] = int((loc.max(axis=-1)<80).sum())
    yellow = a[y-8:y+9,2333+x-8:2333+x+9]
    yellow_n = int(((yellow[:,:,0]<85)&(yellow[:,:,1]>190)&(yellow[:,:,2]>190)).sum())
    records.append(dict(uv_02=[u,v], uv_05=[x,y],
                        xy_m_approx=[(500-y)/20.,(500-x)/20.],
                        gain_yaw_deg=max(yaw_count,key=yaw_count.get),
                        dark_pixels_in_yaw_patches=yaw_count,
                        yellow_ring_pixels=yellow_n))
winner = max(range(6),key=lambda i:records[i]['yellow_ring_pixels'])
assert records[winner]['xy_m_approx']==[1.1,.65]  # independent check against title

# itm_policy.py:542-546,611-619 and traj_visualizer.py:136-144 specify the
# exact integer label, origin and font. Inspect the maximum channel of both
# plates to downweight colored backgrounds. Exclude overwritten green pixels.
plates = [a[344:507,offset+430:offset+672] for offset in (2333,3383)]
observed = np.maximum(*[p.max(axis=-1)/255. for p in plates])
green = np.any([(p[:,:,1].astype(float)-np.maximum(p[:,:,0],p[:,:,2])>60)
                for p in plates],axis=0)
def render(vals):
    z = np.full(observed.shape,255,np.uint8)
    for (u,v),(i,e,s) in zip(centers,vals):
        cv2.putText(z,f'info: {i}, e: {e}, s: {s}',(u-430-60,v-344-10),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,0,1,cv2.LINE_AA)
    return z

# Exhaustively replace one integer at a time over 0..99, not all 18
# jointly. These residuals are visual cross-checks, not calibrated certainties.
seed = [[57,53,3],[51,51,0],[67,44,23],[71,29,42],[57,40,17],[63,61,2]]
fitted = np.array(seed, dtype=int)
def probe(k,field):
    p = fitted.copy()
    variants = []
    for val in range(100):
        p[k,field] = val
        variants.append(render(p))
    variants = np.stack(variants)
    varying = (variants.max(axis=0) > variants.min(axis=0)) & ~green
    residual = ((variants[:,varying]/255. - observed[varying])**2).sum(axis=1)
    return residual

# First update the legible digits. Use the sum relation below for all totals, particularly
# the overlapping total of the fifth label. state.py:1633 adds float gains,
# while itm_policy.py:544 truncates each separately to print integers.
for k in range(6):
    for field in [2,1,0]:
        error = probe(k,field)
        if field==0:
            base = int(fitted[k,1]+fitted[k,2])
            fitted[k,field] = min([base,base+1],key=lambda v:error[v])
        else:
            fitted[k,field] = np.argmin(error)

for k,record in enumerate(records):
    record['selected'] = k==winner
    record['info_e_s_printed_fit'] = fitted[k].tolist()
    checks = {}
    for field,label in enumerate(['info','e','s']):
        error = probe(k,field)
        useful = list(map(int,np.argsort(error)[:3]))
        if field==0:
            base = int(fitted[k,1]+fitted[k,2])
            useful.extend([base,base+1])
        if k==winner and field==1:
            useful.extend([28,29])
        checks[label] = {i:round(float(error[i]),5) for i in useful}
    record['glyph_sse_lower_better'] = checks
    if k==4:
        record['caution']='Partly covered total. e=40 and s=17 imply 57 or 58, with lower residual for 57.'
result = dict(source='4ok3usBNeis:61 B 0378/attempt_01/run/merge_images/1/382.jpg',
              sha256=hashlib.sha256(raw).hexdigest(),
              opencv=cv2.__version__, numpy=np.__version__,
              method='Conditional glyph fitting with manually read starting labels, 0..99. Not SA ordering.',
              pixel_scale_m=.05,
              header_last_goal_xy_manually_read=[1.1,.65],
              initial_glyph_guesses=seed, candidates_in_plot_order=records)
print(json.dumps(result,indent=2))
