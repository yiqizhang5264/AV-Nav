"""Cross-region station ranking, with no semantic labels or navigation oracle."""
import heapq
import math
import ch4_view_route as route

STEP=.25


def measured_view(g,frame,points,f,yaw,pitch,boxes):
    """Test the exact view at the current step. No old photos or detector votes."""
    from ch4_sector_live import check_shot
    from ch4_trip_geometry import frame as project
    from ch4_framing import clipped
    shot=project(g,frame[0][:2],yaw,pitch)
    check=check_shot(frame,points,f)
    cut=clipped(boxes,shot)
    return dict(shot=shot,check=check,clipped=cut,
                usable=bool(shot and check['valid'] and not cut))


def path_lengths(grid, start, cells):
    """One Dijkstra search with the same diagonal restrictions as route.search."""
    pending=set(cells)
    if not route.inside(start) or not grid[start]:
        return {}
    heap=[(0.,start)]
    best={start:0.}
    paths={}
    while pending and heap:
        cost,u=heapq.heappop(heap)
        if cost!=best[u]:continue
        if u in pending:
            pending.remove(u)
            paths[u]=cost
        for dx,dy in route.MOVES:
            v=(u[0]+dx,u[1]+dy)
            if not route.inside(v) or not grid[v]:continue
            if dx and dy and not (grid[u[0],v[1]] and grid[v[0],u[1]]):continue
            alt=cost+route.CELL*math.hypot(dx,dy)
            if alt<best.get(v,math.inf):
                best[v]=alt
                heapq.heappush(heap,(alt,v))
    return paths


def options(grid,start,xy,regions,strength,preferred):
    keys=[route.cell(p) for p in xy]
    paths=path_lengths(grid,route.cell(start),keys)
    return {tuple(p):dict(region=int(r),preferred=bool(preferred and r==preferred),
                          travel_m=paths[k],clear_band_fraction=float(f))
            for p,r,f,k in zip(xy,regions,strength,keys) if k in paths and f>0}


def station_rank(meta):
    """Metre-equivalent scoring proxy. Never substitutes for the live checks.

    One step represents a shot, another is the finite cost of leaving the
    provisional target region. Discount weak-band visibility conservatively.
    """
    def loss(q,theta,r):
        item=meta[q.xy]
        angle=math.radians(route.turn(q.theta-theta))
        offset=math.hypot(q.radius-r,r*angle)
        prior=0. if item['preferred'] else STEP
        return (STEP+prior+offset+item['travel_m'])/item['clear_band_fraction']
    return loss
