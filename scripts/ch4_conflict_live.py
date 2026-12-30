"""Quarantine conflicting semantic evidence without declaring a final rejection.

A verified partial review can oppose a native mask, not a category or region.
Use the measured surfaces in the native frame, never track numbers or proposal
centres alone. The held batch cannot participate in navigation or reconciliation.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import cKDTree

import ch4_binding_live as binding
import ch4_revoke_live as revoke
import ch4_evidence as evidence


def overlap(x, y):
    # x, y contain one measured point per 5 cm cell in the native frame.
    if min(len(x),len(y)) < binding.MIN:
        return None
    nx = int(revoke.near(x,cKDTree(y)).sum())
    ny = int(revoke.near(y,cKDTree(x)).sum())
    if min(nx,ny)<binding.MIN or min(nx/len(x),ny/len(y))<.05:
        return None
    return dict(current=nx,history=ny,coverage=[nx/len(x),ny/len(y)])


def independent(xy, others):
    return all(np.linalg.norm(xy-p)>=.25-1.e-5 for p in others)


@dataclass
class Dispute:
    negatives: list = field(default_factory=list)
    # Repeated yes from one pose or a crop does not lift the hold.
    witness: object = None


class Book:
    def __init__(self):
        self.pending={}
        self.batches=[]
        self.owner=None
        self.checked=None
        self.flags=[]

    def add(self, record):
        item=self.pending.setdefault(record.track,Dispute())
        if not item.negatives or item.negatives[-1].t!=record.t:
            item.negatives.append(record)
            item.witness=None
        self.checked=None

    def matches(self, xyz):
        result={}
        for key,item in self.pending.items():
            for rec in item.negatives:
                m=overlap(xyz,rec.tree.data)
                if m:
                    result.setdefault(key,[]).append(dict(t=rec.t,**m))
        return result

    def decide(self, xyz, t, xy, clean, affirmative):
        hits=self.matches(xyz)
        if not hits:
            return True, None
        info=dict(links=hits,closed_mask=bool(clean),affirmative=bool(affirmative))
        if len(hits)!=1 or not affirmative or not clean:
            return False,dict(info,reason='ambiguous_or_incomplete')
        key=next(iter(hits))
        item=self.pending[key]
        if t<=item.negatives[-1].t or not independent(xy,[v[:2] for r in item.negatives for v in r.poses]):
            return False,dict(info,reason='same_view')
        if max(s['coverage'][0] for s in hits[key])<=.5:
            return False,dict(info,reason='partial_match')
        if item.witness is None:
            item.witness=(t,xy.copy(),xyz.copy())
            return False,dict(info,reason='needs_independent_confirmation')
        step,pose,old=item.witness
        support=overlap(xyz,old)
        if (t<=step or not independent(xy,[pose]) or not support or
                min(support['coverage'])<=.5):
            return False,dict(info,reason='no_independent_support',witness=step)
        del self.pending[key]
        # Admit only the new measurement, never resurrect quarantined points.
        return True,dict(info,reason='corroborated',witness=step,support=support)

    def attach(self,m):
        if self.owner is not m.clouds:
            self.batches=[]
            self.owner=m.clouds
            self.checked=None

    def screen(self,p):
        """Also cover approvals preceding a negative and a late handback write."""
        m,name=p._object_map,p._target_object
        self.attach(m)
        if not self.pending or not m.has_object(name):
            return None
        rows=m.clouds[name]
        if rows is self.checked:
            return None
        block=np.zeros(len(rows),bool)
        stale=[]
        keep=[]
        # Remove the entire disputed write, not only the overlapping extremity.
        for t,batch,xyz in self.batches:
            if self.matches(xyz):
                block |= cKDTree(batch[:,:3]).query(rows[:,:3])[0]<1.e-7
                stale.append(t)
            else:
                keep.append((t,batch,xyz))
        self.batches=keep
        # Reconcile may have replaced the array with a new measured subset.
        # Apply this only to untracked rows, preserving unrelated approvals.
        other=~block
        for _,batch,_ in keep:
            other &= cKDTree(batch[:,:3]).query(rows[:,:3])[0]>=1.e-7
        if other.any() and self.matches(binding.measured(rows[other])):
            for item in self.pending.values():
                for rec in item.negatives:
                    block |= other & revoke.near(rows,rec.tree)
        if block.any():
            old=m.last_target_coord
            m.clouds[name]=rows[~block].copy()
            if not m.has_object(name) or old is None or np.min(np.linalg.norm(m.clouds[name][:,:2]-old[:2],axis=1))>1.e-6:
                revoke.invalidate(p)
            if not m.has_object(name):
                p.fist_detect=True
            self.checked=m.clouds[name]
            return dict(removed=int(block.sum()),retained=int((~block).sum()),stale=stale)
        self.checked=rows
        return None


def book(p):
    if not hasattr(p,'_conflict_books'):
        p._conflict_books={}
    return p._conflict_books.setdefault((id(p._obstacle_map),p._target_object),Book())


class Binder(binding.Binder):
    def write(self,p,name,*args):
        m=p._object_map
        store=book(p)
        store.attach(m)
        old=m.clouds.get(name)
        n=0 if old is None else len(old)
        super().write(p,name,*args)
        row=self.current
        if row['result'] not in ('committed','reused'):
            return
        t=int(p._num_steps)
        new=m.clouds[name][n:]
        xyz=binding.measured(new)
        xy=np.asarray(p._observations_cache['robot_xy'],float)[:2]
        clean=not evidence.edge(np.asarray(args[1]).squeeze()>0)
        allowed,info=store.decide(xyz,t,xy,clean,row['result']=='committed')
        if info:
            store.flags.append(dict(step=t,allowed=allowed,cells=len(xyz),**info))
        if allowed:
            store.batches.append((t,new.copy(),xyz))
            return
        # Roll back before ch4_reconcile can read the vote, before subsequent
        # boxes in this frame, and before native navigation can cache a goal.
        if old is None:
            del m.clouds[name]
        else:
            m.clouds[name]=old
        if row['result']=='committed':
            _,anchor=self.votes.pop()
            self.anchors.remove(anchor)
        row.update(result='disputed',retained=0)
        self.sync(p)
        p.fist_detect=not bool(self.anchors)


class Controller(binding.Controller):
    def rescreen(self):
        update=book(self.policy).screen(self.policy)
        if update:
            if update['stale']:
                self.bank=type(self.bank)((r for r in self.bank if r['vote']!='yes'
                                           or r['t'] not in update['stale']),maxlen=self.bank.maxlen)
            self._pending_reconciliation=None
            self.log('dispute_screen',**update)

    def assess(self,photos,*,prefix_order=None):
        reason=super().assess(photos,prefix_order=prefix_order)
        if reason not in (None,'semantic_negative'):
            return reason
        store=book(self.policy)
        views=[self.captures[s['t']][1] for s in photos]
        rec=revoke.Rejected.from_views(self.track,self.t,views,self.policy._camera_height)
        if rec is None:
            return reason
        if reason is None:
            # Verified active positives already require an independent history
            # or multiple linked, complete and revalidated station images.
            hits=store.matches(rec.tree.data)
            if list(hits)==[self.track]:
                del store.pending[self.track]
                self.log('dispute_resolved',track=self.track,source='active',links=hits)
        elif prefix_order is not None:
            store.add(rec)
            self.log('dispute_pending',track=self.track,rid=self.round,
                     sources=[s['t'] for s in photos],cells=len(rec.tree.data))
            self.rescreen()
        else:
            # A complete rejection is covered by the existing rejection ledger.
            store.pending.pop(self.track,None)
        return reason

    def decide(self):
        store=book(self.policy)
        for note in store.flags:
            self.log('dispute_native',**note)
        store.flags.clear()
        self.rescreen()
        return super().decide()

    def step(self,p,obs):
        action=super().step(p,obs)
        # Correct.decide can replace points after the inner decide has run.
        if action is None:
            self.rescreen()
        return action


def install(dst):
    binding.install(dst,binder=Binder(),controller_type=Controller)
