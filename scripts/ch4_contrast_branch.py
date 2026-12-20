"""Diagnostic branch from a recorded native handback. No labels or future actions in the controller.
The reconstructed alternative is frozen over the branch. The full online test is separate.
"""
import argparse
import ast
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import numpy as np

from ch4_assoc_env import Lab,setup,load,save,sha,digest,check
from ch4_assoc_run import nav
from ch4_reconcile import outline,reconcile,link


def get_goal(run, t, xy, yaw):
    # Only the pre-action polar measurement is used. No semantic map or trajectory endpoint.
    source = (run/'worker.log').read_text(errors='replace').split(f'Step: {t} |',1)[0]
    pat = r'origin theta:\s+([-0-9.e+]+)\s+cur_dis_to_goal:\s+([-0-9.e+]+)\s*$'
    match = re.search(pat,source)
    check(match,'no native polar reading at handback')
    theta,rho = map(float, match.groups())
    a = math.radians(yaw)+theta
    return xy+rho*np.array([math.cos(a),math.sin(a)])


def evidence(a, goal, output):
    import cv2
    meta = load(a.frames/'rebuild.json')
    check(not meta['mask_differences'] and meta['input_sha']==digest(a.run/'active/events.jsonl'),'rebuild')
    log = (a.run/'workspace/vlfm/policy/base_objectnav_policy.py').read_text()
    tree = ast.parse(log)
    tree.body = [v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='parse_vqa_binary_answer']
    scope = dict(re=re)
    exec(compile(tree,'<native-parser>','exec'),scope)
    by_seed = defaultdict(list)
    for i in range(a.start,a.end+1):
        path = a.chat/f'call_{i:03}.json'
        rec = load(path)
        by_seed[rec['seed']].append((path,rec))
    trace, groups = [],defaultdict(list)
    for draw in map(json.loads,(a.run/'draws.jsonl').read_bytes().splitlines()):
        t = draw['t']
        if t>a.t:break
        if draw['caller']['function']!='detection_refinement':continue
        def content(r):
            return r['reply']['choices'][0]['message']['content']
        path,r = [(p,r) for p,r in by_seed[draw['seed']]
                  if sha(content(r).encode())==draw['answer_sha256']][0]
        vote = scope['parse_vqa_binary_answer'](content(r))
        pic = a.frames/f't{t}.npz'
        check(digest(pic)==meta['frames'][t]['sha256'],'archive')
        with np.load(pic) as f:
            matches = []
            for i,m in enumerate(f['raw_masks']):
                rgb = outline(f['rgb'],m)
                jpg = cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))[1].tobytes()
                if r['images']==[sha(jpg)]:matches.append(i)
            idx = matches[0] if len(matches)==1 else None
            usable = idx is not None and bool(f['valid'][idx])
            trace.append(dict(t=t,file=path.name,call_sha=digest(path),vote=vote,index=idx,
                              usable=usable,image_sha=r['images'][0],seed=r['seed']))
            if usable:
                view=dict({k:f[k] for k in ('pose','axes','depth','f')},mask=f['masks'][idx])
                groups[t].append(dict(view=view,t=t,idx=idx,vote=vote))
    bank=[]
    cert=None
    for t,rows in sorted(groups.items()):
        if cert is None:
            cert=reconcile(bank,rows,goal)
        bank.extend(rows)
    save(output/'receipts.json',trace)
    check(cert is not None,'no supported alternative')
    save(output/'certificate.json',dict(goal=goal,**cert['trace']))
    np.savez_compressed(output/'evidence.npz',old=cert['opposed'],new=cert['preferred'])
    if a.arm.startswith('native_'):
        from ch4_reconcile import restrict
        from scipy.spatial import cKDTree
        # Pin the same pre-intervention cloud to the reconstructed evidence.
        with np.load(a.native_snapshot) as snapshot:
            check(np.linalg.norm(snapshot['old_goal']-goal)<1e-5,'wrong goal')
            for key in ('preferred','opposed'):
                check(np.array_equal(snapshot[key],cert[key]),'evidence mismatch')
            cloud=snapshot['cloud']
        check(cloud.shape[1]==4 and np.all(cloud[:,3]==1),'requires native in-range cloud')
        if a.arm=='native_veto':
            cloud=cloud[cKDTree(cert['opposed']).query(cloud[:,:3])[0]>.08]
        elif a.arm=='native_subset':
            cloud=restrict(cloud,cert,goal)
        check(cloud is not None and len(cloud)>0,'empty subset')
        cert['preferred']=cloud[:,:3]
        np.savez_compressed(output/'selected.npz',cloud=cert['preferred'])
    if a.arm in ('single','shared'):
        import ch4_assoc
        from ch4_assoc_policy import shared_cloud
        trace=cert['trace']
        prior,current=trace['pos_t'],trace['t']
        old,=[r for r in groups[prior] if r['vote']=='yes']
        new,=[r for r in groups[current] if r['vote']=='yes']
        views={'a':old['view'],'b':new['view']}
        if a.arm=='single':
            if a.erode:
                from scipy.ndimage import binary_erosion
                views['b']=dict(views['b'],mask=binary_erosion(views['b']['mask'],
                                structure=np.ones((3,3),bool),iterations=a.erode))
            cert['preferred']=ch4_assoc.photo_cloud(views['b'])[0]
            if a.min_neighbors:
                from scipy.spatial import cKDTree
                pts=cert['preferred']
                n=cKDTree(pts).query_ball_point(pts,.05,return_length=True)
                cert['preferred']=pts[n>=a.min_neighbors]
        else:
            meta,pairs=ch4_assoc.evaluate(views)
            check(meta['status']=='linked','inconsistent positive evidence')
            cert['preferred']=shared_cloud(views,meta,pairs)
        check(len(cert['preferred'])>=24,'missing positive support')
        np.savez_compressed(output/'selected.npz',cloud=cert['preferred'])
    return cert


class Branch:
    def __init__(self,out):
        self.logfile=(out/'decisions.jsonl').open('x',buffering=1)

    def log(self,which,**kw):
        self.logfile.write(json.dumps(dict(t=self.t,kind=which,**kw),default=lambda x:x.tolist())+'\n')


def run(a):
    setup(a.root,a.run,a.out)
    import torch
    from PIL import Image
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic=True
    env=Lab(a.run,a.out)
    c=Branch(a.out)
    try:
        env.replay(a.t)
        for k in ('rgb','depth','gps','compass'):
            v=env.obs[k][None]
            check(sha(str((v.dtype.str,v.shape)).encode()+v.tobytes())==env.records[a.t]['pre'][k],k)
        _,fr,yaw,pitch=env.observe()
        check(abs(pitch)<.1,'level handoff only')
        start_m=env.path
        old=get_goal(a.run,a.t,fr[0][:2],yaw)
        cert=evidence(a,old,a.out)
        c.phase='navigate'
        p,model=nav(a.run/'workspace',env.cfg.habitat_baselines.rl.policy,c,True)
        save(a.out/'settings.json',dict(pointnav=model,prefix_sha=sha(bytes(env.actions)),fork=a.t,
            arm=a.arm,seed=0,torch=torch.__version__,script=digest(__file__),reset=True,
            snapshot_sha=digest(a.native_snapshot) if a.native_snapshot else None,
            erode=a.erode,min_neighbors=a.min_neighbors))
        m=ObjectPointCloudMap(erosion_size=0)
        m.reset()
        pts=cert['preferred'] if a.arm!='keep' else old.reshape(1,2)
        m.clouds['hypothesis']=np.column_stack((pts,np.ones(len(pts))))
        prev=np.inf
        while not env.env.episode_over and len(env.actions)-a.t < a.cap:
            c.t=len(env.actions)
            rgb,fr,yaw,pitch=env.observe()
            robot=fr[0][:2]
            p._observations_cache=dict(robot_xy=robot,robot_heading=math.radians(yaw),
                nav_depth=torch.from_numpy(env.obs['depth'][None]).cuda())
            goal=m.get_best_object('hypothesis',robot)
            rho=math.dist(robot,goal)
            if rho<1:
                act=0 if rho<=.6 or abs(rho-prev)<.1 else 1
            else:
                act=int(p._pointnav(goal,stop=True).item())
            prev=rho
            c.log('decision',goal=goal,xy=robot,yaw=yaw,rho=rho,action=act)
            if act==0:
                Image.fromarray(rgb).save(a.out/'stop.png')
            env.execute(act,'branch')
        result=env.report()
        result.update(arm=a.arm,prefix=a.t,branch_actions=env.actions[a.t:],branch_m=env.path-start_m,
                      branch_hits=[t for t in env.collisions if t>=a.t],diagnostic=True)
        save(a.out/'result.json',result)
        print(a.arm,result['over'],result['branch_actions'],result['metrics'])
    finally:
        env.close()
        c.logfile.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','run','frames','chat','out'):
        p.add_argument(key,type=lambda x:Path(x).resolve())
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--end',type=int,required=True)
    p.add_argument('--t',type=int,required=True)
    p.add_argument('--cap',type=int,default=80)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--erode',type=int,choices=(1,2))
    g.add_argument('--min-neighbors',type=int,choices=(8,16))
    p.add_argument('--arm',choices=('keep','reselect','shared','single',
                                    'native_reset','native_veto','native_subset'),required=True)
    p.add_argument('--native-snapshot',type=lambda x:Path(x).resolve())
    args=p.parse_args()
    if args.arm.startswith('native_')!=bool(args.native_snapshot):
        p.error('supply --native-snapshot only for native_* arms')
    if (args.erode or args.min_neighbors) and args.arm!='single':
        p.error('sensitivity analysis applies only to the single surface')
    run(args)
