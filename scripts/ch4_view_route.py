"""Known-free 5cm grid search and a bounded, per-station retry protocol."""
import heapq
import math
import numpy as np

CELL = .05
N = 601
O = N // 2
MOVES = [(x, y) for x in [-1,0,1] for y in [-1,0,1] if x or y]
ATTEMPTS = 2   # initial + exactly one optional repair


def cell(p):
    return tuple(np.rint(np.asarray(p) / CELL).astype(int) + O)


def metric(c):
    return (np.asarray(c) - O) * CELL


def inside(c):
    return all(0 <= i < N for i in c)


def deviation(x, goal, center):
    a, b = (np.asarray(v) - center for v in (x, goal))
    r, r0 = np.linalg.norm(a), np.linalg.norm(b)
    if min(r, r0) < 1e-6:
        return math.inf
    theta = math.atan2(a[0]*b[1]-a[1]*b[0], float(a @ b))
    return math.hypot(r-r0, r0*theta)


def search(grid, start, goal):
    """A*, Euclidean admissible heuristic, no diagonal corner cutting."""
    if any(not inside(c) or not grid[c] for c in (start,goal)):
        return []
    prev = {start:None}
    dist = {start:0.}
    q = [(math.dist(start,goal),0.,start)]
    while q:
        _,g,u = heapq.heappop(q)
        if g > dist[u]:
            continue
        if u == goal:
            chain = []
            while u is not None:
                chain.append(u)
                u = prev[u]
            return chain[::-1]
        for a,b in MOVES:
            v = u[0]+a,u[1]+b
            if not inside(v) or not grid[v]:
                continue
            if a*b and not (grid[u[0],v[1]] and grid[v[0],u[1]]):
                continue
            new = g + math.hypot(a,b)
            if new < dist.get(v, math.inf):
                dist[v] = new
                prev[v] = u
                heapq.heappush(q,(new+math.dist(v,goal),new,v))
    return []


def clear(grid, a, b):
    n = max(1, math.ceil(math.dist(a,b)/CELL*3))
    coords = [cell(x) for x in np.linspace(a,b,n+1)]
    for p,q in zip(coords,coords[1:]):
        if not inside(p) or not inside(q) or not (grid[p] and grid[q] and grid[p[0],q[1]] and grid[q[0],p[1]]):
            return False
    return True


def simplify(grid, start, cells, target):
    result = []
    pt = start
    i = 0
    while i < len(cells)-1:
        for k in range(len(cells)-1, i,-1):
            g = target if k==len(cells)-1 else metric(cells[k])
            if clear(grid, pt,g):
                result.append(g)
                pt,i = g,k
                break
        else:
            return []
    return result or [target]


def turn(delta):
    return (delta+180)%360-180


def can_align(position,goal,locked,within_step):
    """Gate camera adjustment, never semantic acceptance or task STOP.

    A nominal 25 cm separation can round slightly below 25 cm in Habitat.
    Disallow duplicate exposures and compare against actual locked centres.
    """
    distance=math.dist(position,goal)
    if not within_step:
        return distance<=.065
    return distance < .25-1e-5 and all(math.dist(position,s)>=.20 for s in locked)


def transport_yaw(center,original,actual,prior):
    """Transport the registered framing angle to a measured camera centre."""
    a,b=(np.subtract(center,x) for x in (original,actual))
    if min(np.linalg.norm(a),np.linalg.norm(b))<1e-5:
        return None
    prev,now=(math.degrees(math.atan2(q[1],q[0])) for q in (a,b))
    wanted=turn(prior+turn(now-prev))
    return dict(from_bearing=prev,actual_bearing=now,continuous=wanted,
                discrete=turn(30*round(wanted/30)))


def steer(yaw, offset):
    error = turn(math.degrees(math.atan2(offset[1],offset[0])) - yaw)
    if abs(error) > 15.001:
        return 2 if error>0 else 3
    return 1


def tracked_action(yaw, offset, grid, xy):
    """After revisiting a pose on one segment, track its next safe native step."""
    a=steer(yaw,offset)
    if a!=1:return a
    t=math.radians(yaw)
    end=np.asarray(xy)+.25*np.array([math.cos(t),math.sin(t)])
    return 1 if clear(grid,xy,end) else None


def endpoint_action(proposed, yaw, offset, grid, xy, guarded, corridor=False):
    """Use the closest executable heading for short precision segments.
    Veto a forward action outside known free cells in both arms."""
    step = .25*np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    precise = steer(yaw,offset)
    unsafe = proposed==1 and not clear(grid,xy,xy+step)
    # Veto a forward step that would leave a segment's precision corridor.
    # Projection is onto the remaining segment, not an infinite straight line.
    along = np.clip(step@offset / max(1e-12,float(offset@offset)),0.,1.)
    drift = np.linalg.norm(step-along*offset)
    outside = corridor and proposed==1 and drift>.065
    if guarded and (np.linalg.norm(offset) <= .85 or unsafe or proposed==0 or outside):
        if precise==1 and not clear(grid,xy,xy+step):
            return None
        if precise in (2,3) and proposed in (2,3):
            # Both directions are equivalent at the antipode.
            error = turn(math.degrees(math.atan2(offset[1],offset[0])) - yaw)
            if abs(error)>179.99:
                return proposed
        return precise
    return None if unsafe else proposed


def lattice(grid, start, yaw, goal, face, tolerance=.065, max_nodes=18000, terminal=None,
            view_cost=None, travel_risk=None):
    """A* on native 25 cm / 30 degree controls. No pathfinder calls.

    Return turning points for PointNav, not actions to play back.
    Cost: total control steps including final alignment. Lower bound:
    minimum forward count plus minimum net turn count.
    """
    def state(p,h):
        return round(float(p[0]),6),round(float(p[1]),6),int(h)%12

    def heuristic(s):
        required = max(0., math.dist(s[:2],goal)-tolerance)
        turns = abs(turn(s[2]*30-face))/30.
        return math.ceil(required/.250002)+round(turns)

    start=state(start,round(yaw/30))
    dist={start:0}
    parent={start:None}
    q=[(heuristic(start),0,start)]
    checks={}
    winner=None
    best=math.inf
    while q and len(parent)<=max_nodes:
        bound,cost,s=heapq.heappop(q)
        if bound>=best:break
        if cost!=dist.get(s):
            continue
        if heuristic(s)==0 and (terminal is None or terminal(np.asarray(s[:2]))):
            extra=0. if view_cost is None else view_cost(np.asarray(s[:2]))
            if extra<0:raise ValueError('negative terminal cost')
            if cost+extra<best:
                winner=s
                best=cost+extra
            if extra==0:break
            # A forward step from inside the tolerance may improve framing.
        h=s[2]
        options=[state(s,h+1), state(s,h-1)]
        r=math.radians(30*h)
        fwd=state((s[0]+.25*math.cos(r),s[1]+.25*math.sin(r)),h)
        if s not in checks:
            checks[s]=clear(grid,s[:2],fwd[:2])
        if checks[s]:
            options.append(fwd)
        for u in options:
            step=1.
            if travel_risk is not None and u[2]==s[2]:
                step+=float(travel_risk[cell(u[:2])])
                if step<1:raise ValueError('negative motion penalty')
            if cost+step<dist.get(u,math.inf):
                parent[u]=s
                dist[u]=cost+step
                heapq.heappush(q,(dist[u]+heuristic(u),dist[u],u))
    if winner is None:return [],None,len(parent)
    pts=[]
    last=None
    s=winner
    while parent[s] is not None:
        old=parent[s]
        if s[2]==old[2] and last!=s[2]:
            pts.append(np.array(s[:2]))
            last=s[2]
        s=old
    return pts[::-1] or [np.array(start[:2]) if terminal else np.array(goal)],dist[winner],len(parent)
