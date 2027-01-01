"""One-step local stand search. Operates on measured geometry only."""
import math
import numpy as np
import ch4_view_route as route


def unit(a):
    a = math.radians(a)
    return np.array([math.cos(a), math.sin(a)])


def body_clear(frame, focal, yaw):
    """Check the same swept cylinder as sector_live.motor after each turn."""
    _, axes, d = frame
    v, u = np.mgrid[0:480:4, 0:640:4]
    z = d[::4, ::4]
    rel = np.stack([(u+.5-320)*z/focal, (v+.5-240)*z/focal, z], -1) @ axes.T
    along = rel[:,:,:2] @ unit(yaw)
    side = rel[:,:,:2] @ unit(yaw+90)
    inside = (np.maximum(along-.25, 0)**2 + side**2 < .18**2)
    return not np.any((z>=.5) & (z<5.) & (rel[:,:,2]>-.84) & (rel[:,:,2]<0.)
                      & (along>0) & inside)


def blocked(edges, xy, angle):
    # The first centimetres of two diverging moves may share a grid cell.
    # An observed stall rules out only the unsuccessful directed move.
    return any(math.dist(xy, p)<route.CELL and abs(route.turn(angle-a))<15
               for p,a in edges)


def score(xy, clouds):
    # The nearest surface protects clearance. Median range also measures
    # progress toward the bulk of the instance despite foreground clutter.
    d = [np.linalg.norm(c[:,:2]-xy, axis=1) for c in clouds]
    return np.array([[x.min(), np.median(x)] for x in d])


def safe(grid, approved, xy, end):
    return (len(approved)>0 and route.clear(grid, xy, end)
            and np.min(np.linalg.norm(approved-end, axis=1))<=.036)


def landing_grid(grid, approved, xy, yaw, edges):
    """Receding horizon: make all immediate lattice landings as strict as a stand.

    Each heading has a distinct next cell. These vetoes are local to this
    decision. They must not be written back as persistent static obstacles.
    """
    mask = np.ones_like(grid, dtype=bool)
    refused = []
    for dt in range(-5, 7):
        a = route.turn(yaw+30*dt)
        p = xy + .25*unit(a)
        cell = route.cell(p)
        if not route.inside(cell) or not grid[cell]:
            continue
        distance = min(np.linalg.norm(approved-p, axis=1),default=1e6)
        stalled = blocked(edges, xy, a)
        if distance > .036 or stalled:
            mask[cell] = False
            refused.append(dict(angle=a, distance=float(distance),stalled=stalled))
    return mask,refused


def options(grid, approved, xy, yaw, clouds, edges, remaining):
    """Find a certified replacement on the native lattice. No STOP authority."""
    if not len(approved) or not safe(grid, approved, xy, xy):
        return []
    initial = score(xy, clouds)
    choices = []
    for turns in range(-5, 7):
        angle = route.turn(yaw+turns*30)
        end = xy+.25*unit(angle)
        if blocked(edges, xy, angle) or not safe(grid, approved, xy, end):
            continue
        after = score(end, clouds)
        if not np.all((after[:,0]>=.35) & (after[:,0]<=.85)):
            continue
        gain = float((initial[:,1]-after[:,1]).min())
        if gain < route.CELL or np.any(after[:,0] > initial[:,0]+route.CELL):
            continue
        dx,dy = np.median(clouds[-1][:,:2], axis=0)-end
        face = math.degrees(math.atan2(dy,dx))
        cost = abs(turns)+1+int(round(abs(route.turn(face-angle))/30))+1
        if cost>remaining:
            continue
        choices.append(dict(angle=angle, end=end, gain=gain, cost=cost,
                            value=gain/cost, after=after))
    return sorted(choices,key=lambda r:(-r['value'],r['cost']))
