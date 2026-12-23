"""Opt-in instance evidence correction at handback. No access to saved frames or task labels."""
from collections import deque
import hashlib
import numpy as np
import ch4_assoc as assoc


def digest(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def outline(rgb, mask):
    import cv2
    contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(rgb.copy(), contours, -1, (255, 0, 0), 2)


def answers(rgb, boxes, records):
    # An unbound answer cannot affect any surface, including when two masks coincide.
    keys = [digest(outline(rgb,b['mask'])) for b in boxes]
    bound = {}
    for i, key in enumerate(keys):
        votes = {v for k,v in records if k == key}
        if keys.count(key) == 1 and len(votes) == 1:
            bound[i] = votes.pop()
    return bound


def link(a,b):
    return assoc.evaluate(dict(old=a,new=b))[0]


def points(view):
    return assoc.photo_cloud(view)[0]


def reconcile(history, current, goal):
    """Return a rival only on two independent positive tracks and a unique contradiction."""
    if goal is None or sorted(r['vote'] for r in current) != ['no','yes']:
        return None
    neg,pos = sorted(current,key=lambda r:r['vote'])
    rejections, supports = [], []
    for row in reversed(history):
        if row['vote']!='yes':
            continue
        match_n,match_p = link(row['view'],neg['view']), link(row['view'],pos['view'])
        if (match_n['status'],match_p['status']) == ('linked','conflict'):
            if np.min(np.linalg.norm(points(row['view'])[:,:2]-goal,axis=1))<=.08:
                rejections.append((row,match_n,match_p))
        if (match_n['status'],match_p['status']) == ('conflict','linked'):
            supports.append((row,match_p,match_n))
        if supports and rejections:
            break
    if not rejections or not supports:
        return None
    a,b = rejections[0], supports[0]
    def pair(old,now):
        return np.concatenate([points(old[0]['view']),points(now['view'])])
    return dict(opposed=pair(a,neg), preferred=pair(b,pos), latest=points(pos['view']),
                old_goal=np.array(goal).copy(),
                trace=dict(neg_t=a[0]['t'],pos_t=b[0]['t'],t=pos['t'],negative=neg['idx'],
                           positive=pos['idx'],negative_link=a[1],positive_link=b[1],
                           negative_cross=a[2],positive_cross=b[2]))


def restrict(cloud, certificate, goal):
    """Select supported native points only. Never invent an object point or lower a stop gate."""
    from scipy.spatial import cKDTree
    if goal is None or not len(cloud):
        return None
    if np.min(np.linalg.norm(certificate['opposed'][:,:2]-goal,axis=1))>.08:
        return None
    near = lambda key: cKDTree(certificate[key]).query(cloud[:,:3])[0] <= .08
    selected = cloud[near('preferred') & ~near('opposed')]
    cells = np.unique(np.rint(selected[:,:3]/.05),axis=0)
    if len(cells)<24:
        return None
    return selected.copy()


def recent_cloud(cert):
    """Use the recent positive surface only, under the same opposing evidence veto."""
    from scipy.spatial import cKDTree
    pts=cert['latest']
    pts=pts[cKDTree(cert['opposed']).query(pts)[0]>.08]
    if len(np.unique(np.rint(pts/.05),axis=0))<24:
        return None
    return np.column_stack((pts,np.ones(len(pts))))


def latest(dst):
    install(dst,use_latest=True)


def install(dst,*,use_latest=False,controller_type=None):
    from ch4_birth import install as birth
    from ch4_evidence import Controller
    from ch4_live_signal import _surface
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy as B, parse_vqa_binary_answer
    update = B._update_object_map

    def observe(p,*args,**kw):
        client = p.openai_client
        original = client.detection_refinement
        p._reconcile_records = []
        def record(image,*args,**kw):
            answer = original(image,*args,**kw)
            try:
                verdict = parse_vqa_binary_answer(answer)
            except ValueError:
                verdict = 'unknown'
            p._reconcile_records.append((digest(image),verdict))
            return answer
        client.detection_refinement = record
        try:
            return update(p,*args,**kw)
        finally:
            client.detection_refinement = original

    class Correct(controller_type or Controller):
        def decide(self):
            p = self.policy
            if getattr(self,'bank_floor',None) is not self.floor:
                self.bank_floor = self.floor
                self.bank = deque(maxlen=24)
                self._pending_reconciliation = None
            raw = getattr(p,'_reconcile_records',[])
            if raw:
                votes = answers(self.rgb,self.boxes,raw)
                frame = self.frames[-1]
                rows = []
                for idx,vote in votes.items():
                    mask = _surface(frame,self.boxes[idx])
                    if mask is not None and vote in ('yes','no'):
                        view = dict(pose=frame[0],axes=frame[1],depth=frame[2],mask=mask,f=self.f)
                        rows.append(dict(view=view,t=self.t,idx=idx,vote=vote))
                coord = p._object_map.last_target_coord
                self.log('native_bound',n=len(raw),votes=votes,usable=len(rows),goal=coord)
                cert = reconcile(self.bank,rows,coord) if self.phase=='trip' else None
                if cert is not None:
                    if self._pending_reconciliation is None:
                        self._pending_reconciliation = cert
                        self.log('contradiction',goal=coord,detail=cert['trace'])
                if self._pending_reconciliation is not None and self._pending_reconciliation['trace']['t']<self.t:
                    rejected = self._pending_reconciliation['opposed']
                    from scipy.spatial import cKDTree
                    for row in rows:
                        # A new affirmative that visibly backs the disputed surface voids the handback.
                        if row['vote']=='yes' and np.mean(cKDTree(rejected).query(points(row['view']))[0]<=.08)>.5:
                            self.log('contradiction_revoked')
                            self._pending_reconciliation = None
                            break
                self.bank.extend(rows)
            before = self.phase
            act = super().decide()
            if self._pending_reconciliation is not None and (self.phase=='dock' or before=='dock' or self.t-self._pending_reconciliation['trace']['t']>96):
                self._pending_reconciliation = None
            if self.phase=='native' and act is None and self._pending_reconciliation is not None:
                cert,self._pending_reconciliation = self._pending_reconciliation,None
                m = p._object_map
                name = p._target_object
                if m.has_object(name):
                    cloud = m.get_target_cloud(name)
                    xy = m.last_target_coord
                    keep = restrict(cloud,cert,xy)
                    if use_latest and keep is not None:
                        keep = recent_cloud(cert)
                    self.log('handback_filter',old=xy,n=len(cloud),kept=0 if keep is None else len(keep),
                             geometry='latest' if use_latest else 'native_subset')
                    if keep is not None:
                        np.savez_compressed(self.dst/f'switch_{self.t}.npz',cloud=cloud,keep=keep,
                            old_goal=xy,preferred=cert['preferred'],opposed=cert['opposed'])
                        m.clouds[name] = keep
                        m.last_target_coord = None
                        p.min_distance_xy = np.inf
                        self.log('switched',t_evidence=cert['trace']['t'],old=xy,
                                 new=m.get_best_object(name,self.xy))
            return act

    B._update_object_map = observe
    birth(dst,controller_type=Correct)
