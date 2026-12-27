"""Explicit opt-in review and docking adapter. No simulator or evaluator imports."""
import json,math
import numpy as np
import ch4_framing as framing
import ch4_sector_live as live
import ch4_live_signal as signal
import ch4_assoc as assoc
import ch4_assoc_review as semantic
from ch4_final_three import sha


def gate(views):
    if len(views)<2 or any(v is None or not np.any(v['mask']) for v in views.values()):
        return dict(status='insufficient',reason='no_separate_surfaces'),{}
    return assoc.evaluate(views)


def verdict(reply,body):
    ans,result=semantic.parse(reply,body)
    if ans.get('conflict')!='no':return ans,'unknown'
    if body['response_format']['json_schema'].get('name')=='active_single':
        required={'positive':'target_parts','negative':'other_parts','unknown':'uncertain'}
        if ans['basis']!=required[result]:
            return ans,'unknown'
    # An explicit contrary single-view decision must not be overridden by a majority.
    votes={str(v).lower().strip().strip('.') for k,v in ans.items() if k.startswith('view_')}
    if (result=='positive' and 'negative' in votes) or (result=='negative' and 'positive' in votes):
        return ans,'unknown'
    return ans,result


def shared_cloud(views,g,pairs):
    # Independent geometric support only. Never force these samples into the legacy tracker.
    rows=[]
    for k,uv in pairs.items():
        i,j=k.split('__')
        edge=g['edges'].get(k,g['edges'].get(j+'__'+i))
        if edge!='pass' or not len(uv):continue
        v=views[i]
        take=np.zeros_like(v['mask'])
        take[uv[:,1],uv[:,0]]=True
        rows.append(signal._points((v['pose'],v['axes'],v['depth']),take))
    return signal._reduced(np.vstack(rows)) if rows else np.empty((0,3))


def safety(cloud,frame,f,xy,free,delta,clearance):
    distance=float(np.min(np.linalg.norm(cloud[:,:2]-xy,axis=1)))
    support=live.visible(frame,cloud,f)[1]
    ok=(.35<=distance<=.85 and free and abs(delta)<=15.001 and clearance<=.036 and
        live.enough_dock_points(int(support.sum()),len(cloud)))
    return dict(distance=distance,free=bool(free),yaw_error_deg=delta,approved_offset=clearance,
                pixels_supported=int(support.sum()),points=len(cloud),fraction=float(support.mean()),valid=bool(ok))


class Controller(framing.Controller):
    """Per-view frames are held separately from the raw historical volume until verify()."""
    def __init__(self,dst):
        super().__init__(dst)
        self.accepted=None
        self.captures={}
        self.fault=None
        self.authorized=False
        self.sender=None
        self.verification_t=None

    def plan_round(self):
        self.captures.clear()
        super().plan_round()

    def check_framing(self,check,projection):
        checked=super().check_framing(check,projection)
        if not checked['valid'] or not projection:return checked
        frame=self.frames[-1]
        # Multiple target detections require an explicit matching rule, never arbitrary selection.
        mask=signal._surface(frame,self.boxes[0]) if len(self.boxes)==1 and self.boxes[0].get('mask') is not None else None
        if mask is not None:
            self.captures[self.t]=(sha(self.rgb.tobytes()),dict(pose=frame[0],axes=frame[1],
                                    depth=frame[2],mask=mask,f=self.f))
        return checked

    def final_views(self,views):
        for n,v in enumerate(self.exposures):
            x,y,yaw,pitch=v['pose']
            projection=live.tg.frame(self.g,np.array([x,y]),yaw,pitch)
            if not projection:return 'final_geometry_reject'
            v.update(revalidated=True,bbox=projection['bbox'])
            capture=self.captures.get(v['t'])
            if not capture or capture[0]!=v['rgb_sha256']:return 'unbound_surface'
            views['ABC'[n]]=capture[1]  # match IDs refer to image order, never angular slot order

    def correspondence(self,views):
        evidence,pairs=gate(views)
        return evidence,pairs,views

    def verify(self):
        rejection=self.assess(self.exposures)
        if rejection:return self.finish(rejection)
        return self.begin_dock()

    def prepare_review(self, body, target, count):
        """Allow opt-in controllers to change the wording after spatial checks."""
        return body

    def parse_review(self, reply, body):
        return verdict(reply,body)

    def assess(self,photos,*,prefix_order=None):
        """Evaluate evidence without abandoning the trip or issuing any action."""
        self.verification_t=self.t
        self.authorized=False
        self.accepted=None
        views={}
        rejection=(self.final_views(views) if prefix_order is None
                   else self.final_views(views,prefix=photos))
        if rejection:return rejection
        try:
            body=live.review.request(self.plan_doc,self.plan_doc.key,photos,self.model,prefix_order=prefix_order)
        except ValueError:
            if prefix_order is None:raise
            return 'invalid_prefix_manifest'
        manifest=[{k:z for k,z in v.items() if k!='png'} for v in photos]
        self.log('review_request',track=self.track,plan=self.plan_doc,views=manifest,
                 prefix_order=prefix_order)
        if self.fault is not None:views=self.fault(views,manifest)
        g,pairs,geometry_views=self.correspondence(views)
        self.log('association',evidence=g,order=[v['station'] for v in manifest],
                 mask_sha=[sha(v['mask'].tobytes()) for v in views.values()],
                 depth_sha=[sha(v['depth'].tobytes()) for v in views.values()])
        if g['status']!='linked':return 'association_'+g['status']
        shared=shared_cloud(geometry_views,g,pairs)
        if len(shared)<24:return 'too_few_shared_points'
        if len(manifest)==1:
            if g.get('mode')!='single_history':return 'missing_single_history'
            body=semantic.single_request(body,self.plan_doc.target)
        else:
            body=semantic.variant(body,'linked_semantics',g)
        body=self.prepare_review(body,self.plan_doc.target,len(manifest))
        raw=json.dumps(body,allow_nan=False).encode()
        self.log('semantic_request',request_sha=sha(raw),instructions=body['messages'][0]['content'][0]['text'],
                 points=len(shared),original_points=len(self.points))
        if self.sender is None:
            response=live.call(self.port,'/v1/chat/completions',raw)
        else:
            response=self.sender(raw)
        self.log('semantic_response',answer=response)
        try:
            ans,state=self.parse_review(response,body)
        except (KeyError,ValueError,TypeError):
            return 'untrusted_model_response'
        self.log('review',result=ans,verdict=state)
        if state!='positive':return 'semantic_'+state
        self.shared=shared
        self.accepted=(self.track,self.plan_doc.key,self.round)
        self.authorized=True

    def begin_dock(self):
        self.phase='dock'
        self.waypoints=[]
        self.visited={}
        self.dock_goal=None
        return self.dock()

    def dock_pitch(self,delta,clearance):
        """Optional camera action. Only the next real RGB-D can certify a stop."""
        return None

    def dock(self):
        if not self.authorized or self.accepted!=(self.track,self.plan_doc.key,self.round):
            return self.finish('no_joint_clearance')
        if self.t-self.begin>=self.available:return self.finish('budget')
        # Re-certify the actual position using fresh measured free space and the body volume.
        vol=live.local._Volume(self.g,self.xy,local_floor=self.local_floor)
        keys,trail=live.local._keys(self.frames,np.asarray(self.g['center']),self.g['height'])
        for i in keys:vol.integrate(*self.frames[i])
        proof={}
        grid,approved=self.stand_grid(vol,trail,proof)
        self.free=self.free & grid
        clearance=float(np.min(np.linalg.norm(approved-self.xy,axis=1))) if len(approved) else 1.e6
        delta=live.route.turn(live.heading(*(self.g['center']-self.xy))-self.yaw)
        if clearance<=.036 and self.free[live.route.cell(self.xy)] and abs(delta)<15.001:
            look=self.dock_pitch(delta,clearance)
            if look is not None:
                return look
        checks=[safety(p,self.frames[-1],self.f,self.xy,grid[live.route.cell(self.xy)],delta,clearance)
                for p in (self.points,self.shared)]
        self.log('stand_check',xy=self.xy,yaw=self.yaw,pitch=self.pitch,proof=proof,
                 legacy=checks[0],shared=checks[1],remaining=self.available-(self.t-self.begin))
        if clearance>.036:return self.finish('stand_not_certified')
        a=super().dock()
        if a==0:
            if not all(c['valid'] for c in checks):
                self.policy._called_stop=False
                return self.finish('insufficient_stop_support')
            self.log('stop_approved',track=self.track,plan_key=self.plan_doc.key,xy=self.xy)
        if a==1:
            end=self.xy+live.tg.unit(self.yaw)*.25
            if not live.route.clear(self.free,self.xy,end):return self.finish('unsafe_forward')
        return a


def install(dst,condition=None):
    live.install(dst,condition,controller_type=Controller)
