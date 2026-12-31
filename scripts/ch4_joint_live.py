"""Opt-in P0 policy. Only change how a confirmed instance is approached."""
import numpy as np

import ch4_early_live as early
import ch4_sector_live as live
import ch4_assoc_policy as assoc
from ch4_joint_stance import in_range, move_plan


class Controller(early.Controller):
    def begin_dock(self):
        self.last_forward = None
        return super().begin_dock()

    def dock(self):
        if not self.authorized or self.accepted != (self.track, self.plan_doc.key, self.round):
            return self.finish('no_joint_clearance')
        remaining = self.available - (self.t-self.begin)
        if remaining <= 0:
            return self.finish('budget')
        clouds = (self.points, self.shared)
        if any(not len(c) or not np.isfinite(c).all() for c in clouds):
            return self.finish('invalid_dock_evidence')
        distances = [float(np.linalg.norm(c[:, :2]-self.xy, axis=1).min()) for c in clouds]
        if all(map(in_range, distances)):
            # Original pitch, angle, live depth and body checks are the only
            # authority to stop. Never accept a projected stance as an arrival.
            self.waypoints = []
            self.dock_goal = None
            return super().dock()

        vol = live.local._Volume(self.g, self.xy, local_floor=self.local_floor)
        keys, trail = live.local._keys(self.frames, np.asarray(self.g['center']), self.g['height'])
        for i in keys:
            vol.integrate(*self.frames[i])
        proof = {}
        grid, approved = self.stand_grid(vol, trail, proof)
        self.free = self.free & grid
        offset = min(np.linalg.norm(approved-self.xy, axis=1), default=1.e6)
        delta = live.route.turn(live.heading(*(self.g['center']-self.xy))-self.yaw)
        checks = [assoc.safety(c, self.frames[-1], self.f, self.xy,
                  grid[live.route.cell(self.xy)], delta, float(offset)) for c in clouds]
        self.log('stand_check', xy=self.xy, yaw=self.yaw, pitch=self.pitch, proof=proof,
                 legacy=checks[0], shared=checks[1], remaining=remaining)
        if offset > .036:
            return self.finish('stand_not_certified')
        # Re-observe at level before motion. Keep the confirmed track and the
        # original episode and per-review budgets. Neither is reset here.
        look = self.level()
        if look:
            self.log('joint_reposition', track=self.track, distances=distances,
                     reason='level_before_move', action=look)
            return look
        plan = move_plan(self.free, approved, self.xy, self.yaw, np.asarray(self.g['center']),
                         *clouds, remaining)
        if plan is None:
            self.log('joint_reposition', track=self.track, distances=distances, reason='no_safe_route')
            return self.finish('no_joint_dock_route')
        # Recede by one native action only. The lattice supplies the next
        # waypoint, not an action override; keep PointNav and swept body tests.
        self.waypoints = [plan['next_xy']]
        self.dock_goal = plan['goal']
        face = live.heading(*(self.g['center']-self.dock_goal))
        def terminal(p):
            return (np.min(np.linalg.norm(approved-p, axis=1)) <= .036 and
                    all(in_range(np.linalg.norm(c[:, :2]-p, axis=1).min()) for c in clouds))
        action = self.motor(self.dock_goal, live.route.turn(30*round(face/30)), terminal)
        self.log('joint_reposition', track=self.track, distances=distances, plan=plan,
                 reason='dual_distance', action=action)
        if action not in (1, 2, 3):
            return self.finish('joint_motion_veto')
        if action == 1:
            end = self.xy + .25*live.tg.unit(self.yaw)
            if not live.route.clear(self.free,self.xy,end):
                return self.finish('unsafe_forward')
        return action


def install(dst):
    early.conflict.binding.install(dst, binder=early.conflict.Binder(), controller_type=Controller)
