"""Robot camera candidates and visible source pixels from the frozen source experiment (562ca9c)."""
import numpy as np

PLANS = dict(stay=[], left=[2], right=[3], forward=[1],
             diagonal_left=[2, 1, 3], diagonal_right=[3, 1, 2])


def plan_pose(sequence):
    yaw, dx, dz = 0., 0., 0.
    for cmd in sequence:
        if cmd == 1:
            dx += .25*np.sin(yaw)
            dz += .25*np.cos(yaw)
        else:
            yaw += np.deg2rad(-30 if cmd == 2 else 30)
    return yaw, dx, dz


def view_plans(depth, mask, extended):
    plans = dict(PLANS)
    if not extended:
        return plans
    y,x = np.where(mask & np.isfinite(depth) & (depth>=.5) & (depth<=5))
    focal = 320/np.tan(np.deg2rad(79/2))
    anchor = None
    if len(x):
        z = depth[y,x]
        anchor = np.median((x-320)*z/focal), np.median(z)
    for direction, orientation in (("ahead",[]), ("retreat",[3]*6), ("side_left",[2]*3), ("side_right",[3]*3)):
        for steps in (2,4):
            moves = orientation+[1]*steps
            yaw, dx, dz = plan_pose(moves)
            desired = 0 if anchor is None else np.rad2deg(np.arctan2(anchor[0]-dx, anchor[1]-dz))
            diff = ((desired - np.rad2deg(yaw) + 180) % 360) - 180
            quant = int(np.rint(diff/30))
            plans[f"{direction}{steps}_aim"] = moves + [2 if quant<0 else 3]*abs(quant)
    return plans


def projected_scores(depth, mask, plans):
    """Use only the source segmented surface, nominal commands and camera model."""
    valid = np.isfinite(depth) & (depth >= .5) & (depth <= 5)
    y, x = np.where(valid)
    z = depth[y,x]
    f = 320 / np.tan(np.deg2rad(79 / 2))
    pts = np.column_stack(((x-320)*z/f, (y-240)*z/f, z))
    source_mask = mask[y,x]
    scores = {}
    for name, sequence in plans.items():
        yaw, dx, dz = plan_pose(sequence)
        px, py, pz = (pts - [dx,0,dz]).T
        new_z = px*np.sin(yaw) + pz*np.cos(yaw)
        ix = np.where((new_z >= .5) & (new_z <= 5))[0]
        u = np.rint(320 + f*(px[ix]*np.cos(yaw)-pz[ix]*np.sin(yaw))/new_z[ix]).astype(int)
        v = np.rint(240 + f*py[ix]/new_z[ix]).astype(int)
        inside = (u>=0)&(u<640)&(v>=0)&(v<480)
        ix, pixels = ix[inside], (v[inside]*640 + u[inside])
        buf = np.full(480*640, np.inf)
        np.minimum.at(buf, pixels, new_z[ix])
        keep = source_mask[ix] & (buf[pixels]==new_z[ix])
        scores[name] = int(len(np.unique(pixels[keep])))
    return scores
