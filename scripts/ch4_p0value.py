"""Prefix-only acquisition proxy for IEAO-Nav. Never authorizes STOP or a negative label."""
import math
import numpy as np
from ch4_retry_turn import cost as lattice_cost

F = 320 / math.tan(math.radians(79/2))
POLICIES = ('protected', 'unprotected', 'last_only', 'net_yaw', 'budget_only',
            'old_cap', 'novelty_only', 'only_miss', 'half_cost', 'double_cost')


def patches(g):
    """Equal subareas within each face, FLU coordinates in metres."""
    L,D,H = g['size']
    size=np.array([L,D,H],float)
    if not np.isfinite(size).all() or min(size)<=0:
        raise ValueError('size')
    a,b=g['tangent'],g['front']
    axes=np.array([[*a,0],[*b,0],[0,0,1]],float)
    if not np.allclose(axes@axes.T,np.eye(3),atol=1e-3):
        raise ValueError('axes')
    center=np.array([*g['center'],g.get('bottom_z_m',0)+H/2.])
    grid=np.array(np.meshgrid(*[((np.arange(5)+.5)/5-.5)]*2)).reshape(2,-1).T
    xyz=[]; normals=[]; weight=[]
    for k in range(3):
        ij=[i for i in range(3) if i!=k]
        for sign in (-1.,1.):
            base=np.zeros((len(grid),3))
            base[:,k]=sign*.5
            base[:,ij]=grid
            xyz.extend(center + (base*size)@axes)
            normals.extend([axes[k]*sign]*len(grid))
            weight.extend([size[ij].prod()/len(grid)]*len(grid))
    return np.array(xyz),np.array(normals),np.array(weight)


def visibility(g, surf, pose, box=None):
    """Frustum and self-facing proxy; external occlusion must be checked separately."""
    points,normals,_=surf
    x,y=pose['xy']
    vec=points-np.array([x,y,g['height']])
    norm=np.maximum(1e-6,np.linalg.norm(vec,axis=1))
    incidence=np.clip(-(normals*vec).sum(axis=1)/norm,0,1)
    yaw,pitch=map(math.radians,(pose['yaw'],pose['pitch']))
    f=vec[:,0]*math.cos(yaw)+vec[:,1]*math.sin(yaw)
    z=f*math.cos(pitch)+vec[:,2]*math.sin(pitch)
    u=320+F*(vec[:,0]*math.sin(yaw)-vec[:,1]*math.cos(yaw))/np.maximum(.0001,z)
    v=240-F*(vec[:,2]*math.cos(pitch)-f*math.sin(pitch))/np.maximum(.0001,z)
    inside=(z>=.5)&(z<5.)&(u>=0)&(u<640)&(v>=0)&(v<480)
    if box is not None:
        l,t,r,b=box
        inside &= (u>=l)&(u<r)&(v>=t)&(v<b)
    return incidence*inside


def quality(exp):
    c=exp['check']
    # Pointwise depth fractions are observations of opportunity, never class truth.
    return min(1.,max(0.,float(c.get('supported',0.))*float(c.get('in_frame',0.))))


def clipped(c):
    return bool(c.get('detector_clipped') or c.get('measured_edge'))


def miss(exp,obs,yolo):
    c=exp['check']
    return bool(exp['projected'] and c.get('reason')=='no_unique_live_mask'
                and c.get('geometry_before_binding') and c.get('n',0)>0
                and c.get('in_frame')==1 and c.get('valid') is False
                and yolo and yolo.get('ran') is True and yolo.get('boxes')==[]
                and obs.get('boxes')==[] and not obs.get('native_cloud'))


def acquisition(g,goal,shot,past):
    """Score a proposed location without its RGB, depth or simulator visibility.

    A prior accidental double observation contributes at most once per patch.
    The most recently predicted angular change is retained as a diagnostic.
    """
    surf=patches(g)
    weights=surf[-1]
    target=visibility(g,surf,dict(xy=goal,yaw=shot['yaw'],pitch=shot['pitch']))
    gross=float(target@weights)
    if not gross>1.e-8:
        return None
    records=[visibility(g,surf,x['pose'],x.get('box'))*x['q'] for x in past]
    if not records or not np.any(records[-1]>0):
        return None
    best=np.maximum.reduce(records)
    def delta(seen):
        return max(0.,min(1.,float(np.maximum(target-seen,0)@weights)/gross))
    rem=delta(best)
    newest=delta(records[-1])
    last=past[-1]
    # Normalized increase in linear target size from the projected support hull.
    def width(box):
        l,t,r,b=box
        return math.sqrt(max(0.,r-l)*max(0.,b-t))
    old=last.get('extent')
    scale=0. if not old else max(0.,1-width(old)/max(1.,width(shot['bbox'])))
    old_edge=last.get('edge')
    edge=0.
    if old_edge is not None and last.get('clip'):
        edge=min(1.,max(0.,(float(shot['edge'])-old_edge)/.05))
    extra=max(scale,edge)
    return dict(area=gross, novelty=rem, last_novelty=newest, scale=scale,
                edge=edge, gain=rem+(1-rem)*extra,
                last_gain=newest+(1-newest)*extra)


def decide(info):
    """Compare marginal opportunity with the remaining usable horizon.

    No threshold is derived from any outcomes. Out-of-domain states retain
    the existing policy. Alternative rules never select the main rule.
    """
    if info['stage']!='repair':
        return {key:False for key in POLICIES}
    h=max(1,info['remaining']-info['reserve'])
    c=info['planned']
    g=info['gain']
    safe=info['protect']=='none'
    return dict(protected=safe and g*h<=c,
                unprotected=g*h<=c,
                last_only=safe and info['last_gain']*h<=c,
                net_yaw=safe and g*h<=info['direct'],
                budget_only=safe and c>info['remaining']-info['reserve'],
                old_cap=c>=info['cap'],
                novelty_only=safe and info['novelty']*h<=c,
                only_miss=safe and info['cause']=='miss' and g*h<=c,
                half_cost=safe and g*h<=.5*c,
                double_cost=safe and g*h<=2*c)


def entry(ev,i):
    """Only allow the leading prefix; caller passes a slice through route inclusive."""
    assert i==len(ev)-1 and ev[i]['event']=='route'
    route=ev[i]
    t=route['t']
    def find(tag,lower=0):
        return next((j for j in range(i-1,lower-1,-1) if ev[j]['event']==tag),-1)
    pi=find('proposal'); oi=find('station_order'); ti=find('trigger'); ri=find('round')
    if min(ti,ri,oi,pi)<0 or not ti<=ri<pi<oi<i or ev[pi]['t']!=t or ev[oi]['t']!=t:
        return None,'not_first_dispatch'
    p=ev[pi]
    if not p['plan'] or not route.get('points'):
        return None,'no_path'
    track=p['track']
    if track!=ev[ti]['track'] or ev[ri]['track']!=track or ev[ri]['rid']!=p['rid']:
        return None,'track_change'
    if any(q['event']=='override' and q['t']==t for q in ev[:i]):
        return None,'already_issued'
    slot=ev[oi]['queue'][0]
    if slot not in p['report'].get('shots',{}):
        return None,'missing_shot'
    goal=p['plan']['goals']['ABC'.index(slot)]['xy']
    if math.dist(goal,route['goal'])>1.e-5:
        return None,'different_endpoint'
    shot=p['report']['shots'][slot]
    g=p['geometry']
    obs={q['t']:q for q in ev if q['event']=='obs'}
    yolo={q['t']:q for q in ev if q['event']=='review_yolo'}
    if t not in obs or ev[ti]['t'] not in obs:
        return None,'pose'
    now=obs[t]
    if now.get('floor')!=obs[ev[ti]['t']].get('floor'):
        return None,'floor_change'
    steps=lattice_cost(now,route['points'],shot)
    poses=[]
    def record(o,q,**kw):
        poses.append(dict(pose=o,q=q,**kw))
    seed=ev[ti]
    source=obs[seed['t']]
    ids=[k for tt,k in seed.get('lineage',[]) if tt==seed['t']]
    if len(ids)==1 and 0<=ids[0]<len(source['boxes']):
        box=source['boxes'][ids[0]][0]
        record(source,1.,box=box,extent=box)
    relevant=[]
    for j in range(ti,i):
        v=ev[j]
        if v['event']=='update':
            a=v['info']
            if a.get('matched') and a.get('updated') and a.get('bbox') and v['t'] in obs:
                record(obs[v['t']],min(1.,max(0.,a.get('recall',1.))),box=a['bbox'],extent=a['bbox'])
        if v['event']=='exposure' and v['t'] in obs and j>ri:
            proj=v.get('projected') or {}
            record(obs[v['t']],quality(v),edge=proj.get('edge'),extent=proj.get('bbox'),
                   clip=clipped(v['check']))
            if v.get('slot')==slot:
                relevant.append(j)
    stage='repair' if p['repair'] else 'first'
    protect='first_view'
    cause='initial'
    if stage=='repair':
        failure=find('station_failure',ri)
        if not relevant or failure<=relevant[-1] or ev[failure]['station']!=slot or ev[failure]['reason']!='visibility':
            return None,'not_visual_retry'
        j=relevant[-1]
        v=ev[j]
        a=obs[v['t']]
        if v['check'].get('valid') and v.get('projected'):
            return None,'prior_valid'
        if any(q['event']=='exposure' for q in ev[j+1:i]):
            return None,'different_prior'
        if any(q['event']=='update' and q['info'].get('updated') for q in ev[j+1:i]):
            return None,'new_geometry'
        y=yolo.get(v['t'])
        is_miss=miss(v,a,y)
        is_edge=clipped(v['check'])
        cause='miss' if is_miss else ('edge' if is_edge else 'ambiguous_or_other')
        repeated=is_edge and len(relevant)>1 and clipped(ev[relevant[-2]]['check'])
        protect='none'
        if not (is_miss or repeated):
            protect='not_clear_miss_or_repeated_clip'
        elif now.get('native_cloud') or a.get('native_cloud'):
            protect='existing_native_cloud'
        elif any(q['event'] in ('review_request','native_binding','native_joint_certificate')
                 or (q['event']=='native_bound' and 'yes' in q.get('votes',{}).values())
                 or (q['event']=='exposure' and q['check'].get('valid') and q['projected'])
                 for k,q in enumerate(ev[:i]) if k>=ti or
                 (q['t']==seed['t'] and q['event'] in ('native_bound','native_binding','native_joint_certificate'))):
            protect='existing_review'
        elif len(a.get('boxes',[]))>1 or len(now.get('boxes',[]))>1 or (y and len(y.get('boxes',[]))>1):
            protect='multi'
        elif now['t']!=a['t'] and now.get('boxes'):
            protect='new_box'
        elif repeated and (not v.get('projected') or not y or not y.get('ran')):
            protect='uncertified_edge'
    gain=acquisition(g,goal,shot,poses)
    if gain is None:
        return None,'unsupported_surface'
    dist=math.dist(goal,g['center'])
    left=min(499-t,ev[ri]['budget']-(t-ev[ri]['start']))
    reserve=1+math.ceil(dist/.25)
    info=dict(t=t,line=i+1,stage=stage,cause=cause,protect=protect,slot=slot,
              rid=p['rid'],track=track,activation=seed['t'],previous=len(poses),
              remaining=left,reserve=reserve,cap=math.ceil(math.pi*dist)+2,
              gain_per_step=gain['gain']/max(1,steps['planned']),**gain,**steps)
    info['defer']=decide(info)
    return info,None
