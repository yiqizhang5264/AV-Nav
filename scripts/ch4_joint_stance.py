"""Find a reachable stand satisfying both point-set distances on the native action lattice."""
import heapq
import math

import numpy as np
from scipy.spatial import cKDTree

import ch4_view_route as route


def in_range(d):
    return .35 <= d <= .85


def move_plan(grid, approved, xy, yaw, center, historical, shared, remaining, max_nodes=18000):
    """Minimize forward and turn actions, including alignment. Never certifies STOP.

    The 5 cm map only supplies an admissible bound. The search checks both
    distances at the continuous endpoint of native actions. A forward waypoint
    is handed to the existing measured-depth motion guard.
    """
    if remaining < 2 or len(approved) == 0:
        return None
    trees = [cKDTree(p[:, :2]) for p in (historical, shared)]
    # The minimum distance to a set is 1-Lipschitz. A valid endpoint can be
    # 36 mm from its certified grid location. Do not discard edge cells.
    ds = np.array([tr.query(approved)[0] for tr in trees])
    near = approved[np.all((ds >= .35-.036-1e-7) & (ds <= .85+.036+1e-7), axis=0)]
    if not len(near):
        return None
    region = cKDTree(near)
    def state(x, y, h):
        return (round(float(x), 7), round(float(y), 7), h % 12)
    def heuristic(s):
        return math.ceil(max(0., region.query(s[:2])[0]-.036-1e-6)/.250001)
    def at(s):
        return np.array(s[:2])
    start = state(*xy, 0)
    start_cost = heuristic(start)
    queue = [(start_cost, 0, start)]
    distance = {start: 0}
    parent = {start: None}
    best, win = remaining, None  # reserve the terminal action
    nodes = 0
    while queue and nodes < max_nodes:
        bound, cost, s = heapq.heappop(queue)
        if bound >= best:
            break
        if cost != distance[s]:
            continue
        nodes += 1
        p, h = at(s), s[2]
        theta = yaw + 30*h
        if (cost and region.query(p)[0] <= .036 and route.inside(route.cell(p))
                and grid[route.cell(p)] and all(in_range(tr.query(p)[0]) for tr in trees)):
            face = math.degrees(math.atan2(*(center-p)[::-1]))
            turns = int(math.ceil(max(0., abs(route.turn(face-theta))-15.001)/30))
            if cost+turns < best:
                win, best = s, cost+turns
                if not turns:
                    break
        cand = [state(*p, h+1), state(*p, h-1)]
        angle = math.radians(theta)
        nxt = state(*(p + .25*np.array([math.cos(angle), math.sin(angle)])), h)
        if route.clear(grid, p, at(nxt)):
            cand.append(nxt)
        for v in cand:
            if cost+1 < distance.get(v, math.inf):
                distance[v] = cost+1
                parent[v] = s
                heapq.heappush(queue, (cost+1+heuristic(v), cost+1, v))
    if win is None:
        return None
    s = win
    points = []
    while parent[s] is not None:
        prev = parent[s]
        if prev[2] == s[2]:
            points.append(at(s))
        s = prev
    if not points:
        return None
    return dict(goal=at(win), next_xy=points[-1], steps=best, nodes=nodes,
                distances=[float(tr.query(at(win))[0]) for tr in trees])
