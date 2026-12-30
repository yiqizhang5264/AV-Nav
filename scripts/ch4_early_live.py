"""Suspend an active search for a surface with complementary negative evidence.

No change to the native veto, recovery, prompt, ordinary STOP, or evaluator.
All poses, image IDs and depth samples are from already verified stations.
"""
from dataclasses import dataclass, field
import numpy as np
import ch4_conflict_live as conflict
import ch4_evidence as ev
from ch4_object_memory import ObjectMemory

STEP = .25
TURN = 30.
MIN_CELLS = conflict.binding.MIN
# As in ObjectMemory.lookup, insist on bilateral support of both measurements.
MIN_COVERAGE = .20


@dataclass
class Observation:
    rec: object
    steps: frozenset
    digests: frozenset
    poses: np.ndarray
    origin: float = 0.


def observation(rec, photos):
    return Observation(rec, frozenset(p['t'] for p in photos),
                       frozenset(p['rgb_sha256'] for p in photos),
                       np.array([p['pose'] for p in photos],float))


def evidence_pair(a,b):
    """Shared photos never count twice, even across growing prefix requests."""
    proof=dict(first=sorted(a.steps),second=sorted(b.steps))
    if (a.rec.track!=b.rec.track or a.steps & b.steps or a.digests & b.digests):
        return False,dict(proof,reason='overlapping_inputs_or_wrong_track')
    sa,sb=a.rec.samples,b.rec.samples
    link=conflict.overlap(sb,sa)
    proof['surface']=link
    if not link or min(link['coverage'])<MIN_COVERAGE:
        return False,dict(proof,reason='unresolved_surface')
    # Use the nearest pair of executed poses, not nominal station names.
    dist=np.linalg.norm(a.poses[:,None,:2]-b.poses[None,:,:2],axis=2)
    i,j=np.unravel_index(np.argmin(dist),dist.shape)
    x,y=a.poses[i],b.poses[j]
    baseline=float(dist[i,j])
    angle=max(abs((x[2]-y[2]+180.)%360.-180.),abs(x[3]-y[3]))
    # Measure change of viewing distance on the same shared surface.
    shared=sb[conflict.revoke.near(sb,conflict.cKDTree(sa))]
    range_a=np.linalg.norm(shared-a.rec.poses[i,:3],axis=1)
    range_b=np.linalg.norm(shared-b.rec.poses[j,:3],axis=1)
    scale=float(abs(np.median(range_a)-np.median(range_b)))
    new=len(sb)-link['current']
    proof.update(baseline_m=baseline,angle_deg=float(angle),range_change_m=scale,
                 new_cells=new,new_fraction=new/len(sb))
    if baseline<STEP-1.e-5:
        return False,dict(proof,reason='same_position')
    if not ((new>=MIN_CELLS and new/len(sb)>=.05) or
            scale>=STEP-1.e-5 or angle>=TURN-1.e-3):
        return False,dict(proof,reason='redundant')
    return True,dict(proof,reason='complementary')


@dataclass
class History:
    store: object
    dispute: object
    track: str
    samples: list = field(default_factory=list)
    suspended: bool = False

    def valid(self):
        return self.store.pending.get(self.track) is self.dispute

    def paused(self):
        return self.valid() and self.suspended and self.dispute.witness is None

    def consider(self,obs,opposed):
        if opposed or self.dispute.witness is not None:
            # An independent contrary observation invalidates the earlier pair.
            self.samples.clear()
            self.suspended=False
            return False,dict(reason='counterevidence')
        proof=dict(reason='first_reliable_negative')
        for old in self.samples:
            valid,proof=evidence_pair(old,obs)
            if valid:
                self.suspended=True
                break
        self.samples.append(obs)
        return self.suspended,proof


class Memory(ObjectMemory):
    """Separate review-only pause, automatically lifted on native correction."""
    def __init__(self):
        super().__init__()
        self.histories={}

    def record(self,target,track,store):
        pending=store.pending[track]
        key=(target,track)
        h=self.histories.get(key)
        if h is None or h.dispute is not pending:
            h=self.histories[key]=History(store,pending,track)
        return h

    def blocked(self,target,track,xy,t):
        h=self.histories.get((target,track))
        if h and h.paused():
            return 'negative_consensus'
        return super().blocked(target,track,xy,t)

    def lookup(self,target,frame,mask,points,origin_z,focal,t):
        match=super().lookup(target,frame,mask,points,origin_z,focal,t)
        # A previously unknown ID can still hit a measured negative surface.
        # Recheck before the expensive size prior. Never veto a nearby centre.
        if match['blocked'] or match['track'] or match['status']=='ambiguous':
            return match
        pose,axes,depth=frame
        current=dict(pose=pose+np.array([0.,0.,origin_z]),axes=axes,
                     mask=mask,depth=depth,f=focal)
        hits={}
        for (category,k),h in self.histories.items():
            if category!=target or not h.paused():
                continue
            for item in h.samples:
                rec=item.rec
                cloud=rec.samples+np.array([0.,0.,item.origin])
                score=ev.support(cloud,current)
                if score['status']=='linked' and min(score['coverage'])>=MIN_COVERAGE:
                    hits[k]=score
        if len(hits)==1:
            k=next(iter(hits))
            if not any(other!=k and any(row['possible'] for row in rows)
                       for other,rows in match['scores'].items()):
                return dict(match,blocked='negative_consensus',evidence_track=k,
                            evidence_score=hits[k])
        return match


class Controller(conflict.Controller):
    def __init__(self,dst):
        super().__init__(dst)
        self.object_memory=Memory()

    def accept_station(self,v):
        # Same prefix validation and successful path as ch4_evidence. Dispatch
        # the continuation below it exactly once, without a second Qwen call.
        if len(self.queue)>1 and getattr(self,'station_order',()):
            photos=[dict(s) for s in (*self.exposures,v)]
            store=conflict.book(self.policy)
            previous=store.pending.get(self.track)
            witness=previous is not None and previous.witness is not None
            active=tuple(x for _,_,x in store.batches)
            reason=self.assess(photos,prefix_order=self.station_order)
            detail=dict(track=self.track,rid=self.round,plan_key=self.plan_doc.key,
                        completed=[s['station'] for s in photos],remaining=self.queue[1:])
            if reason is None:
                self.log('early_confirmed',**detail)
                self.exposures=photos
                self.queue=[]
                self.pending=self.cached=None
                return self.begin_dock()
            pending=store.pending.get(self.track)
            # The existing semantic decision already requires sufficient
            # evidence, no conflict, validated station poses and 3-D links.
            if (reason=='semantic_negative' and pending is not None and
                    pending.negatives and pending.negatives[-1].t==self.t):
                rec=pending.negatives[-1]
                item=observation(rec,photos)
                item.origin=float(self.origin_z)
                opposed=witness or any(conflict.overlap(x,rec.tree.data) for x in active)
                state=self.object_memory.record(self.target,self.track,store)
                stop,proof=state.consider(item,opposed)
                self.log('negative_evidence',exit_review=stop,proof=proof,**detail)
                if stop:
                    self.log('early_review_exit',reason='negative_consensus',**detail)
                    self.exposures=photos
                    self.queue=[]
                    self.pending=self.cached=None
                    # No formal object rejection and no STOP. Existing finish
                    # archives the track and restores horizontal pitch as needed.
                    return self.finish('negative_consensus')
            self.log('early_deferred',reason=reason,**detail)
        return super(ev.Controller,self).accept_station(v)


def install(dst):
    conflict.binding.install(dst,binder=conflict.Binder(),controller_type=Controller)
