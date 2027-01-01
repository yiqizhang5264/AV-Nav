"""Offline audit: evaluate native stop predicate on a logged stair/approach conflict.
No synthetic policy suffix; no choice of frame based on ground truth.
"""
import os,sys,ast,json,hashlib,subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from ch4_night_geo import hs, np, read,jl,R,anal
import habitat.tasks.nav.nav as nav

def predicate(src):
    # Check the exact recorded implementation instead of copying the cutoffs.
    nodes=[n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.If)
           and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name)
           and n.test.left.id=='cur_dis_to_goal' and isinstance(n.test.ops[0],ast.Lt)]
    assert len(nodes)==1
    outer=nodes[0]
    inner=outer.body[0]
    assert isinstance(inner,ast.If)
    assert 'pointnav_action = self._stop_action' in ast.unparse(inner.body)
    assert 'self._called_stop = True' in ast.unparse(inner.body)
    assert 'self.min_distance_xy = cur_dis_to_goal' in ast.unparse(inner.orelse)
    expr=ast.Expression(ast.BoolOp(ast.And(),[outer.test,inner.test]))
    assert all(isinstance(z,(ast.Expression,ast.Compare,ast.Name,ast.Load,ast.Attribute,ast.BinOp,
              ast.Sub,ast.Constant,ast.Lt,ast.LtE,ast.BoolOp,ast.And,ast.Or,ast.Call))for z in ast.walk(expr))
    assert all(ast.unparse(z.func)=='np.abs' for z in ast.walk(expr)if isinstance(z,ast.Call))
    c=compile(ast.fix_missing_locations(expr),'<recorded native stop predicate>','eval')
    return lambda d,old:bool(eval(c,dict(__builtins__={},cur_dis_to_goal=d,self=NS(min_distance_xy=old),np=np)))

def metric(stop,d):
    score=nav.Success(sim=None,config=NS(success_distance=.1))
    measure=NS(get_metric=lambda:d)
    task=NS(is_stop_called=stop,measurements=NS(measures={nav.DistanceToGoal.cls_uuid:measure}))
    score.update_metric(None,task)
    return score.get_metric()

def audit(tr,run):
    import re
    path=Path(tr['run'])
    text=(path/'worker.log').read_text(errors='replace')
    navs={int(k):m.strip() for k,m in re.findall(r'Step: (\d+) \| Mode: ([^|\n]+) \| Action:',text)}
    guards={z['t']:z for z in jl(path/'active/events.jsonl') if z['event']=='native_guard'}
    src=(path/'workspace/vlfm/policy/base_objectnav_policy.py').read_text()
    rule=predicate(src)
    pre=jl(path/'prefix.jsonl')
    terminal=pre[-1]['action']==0
    assert tr['matched'] and metric(terminal,tr['last'])==run['success']
    rows=[]
    for t,g in guards.items():
        if not (t-1 in guards and navs.get(t-1)=='navigate' and
                navs.get(t) in ('look_down','look_down_twice','climb_stair','climb_stair_initialize')
                and g['reason']=='approach' and g['has_box'] and g['goal']==guards[t-1]['goal']):
            continue
        prev=guards[t-1]['distance_m']
        assert not rule(prev,float('inf')) and pre[t-1]['action']==1
        eligible=rule(g['distance_m'],prev)
        # Only here, after the selector, consult offline task geometry.
        dist=tr['distances'][t]
        rows.append(dict(t=t,goal=g['goal'],previous=prev,now=g['distance_m'],actual=navs[t],
                   actual_action=pre[t]['action'],native_would_stop=eligible,navmesh_distance=dist,
                   actual_success=metric(pre[t]['action']==0,dist),conditional_success=metric(eligible,dist)))
    return dict(uid=tr['uid'],kind=tr['kind'],run=tr['run'],guard_steps=len(guards),
                code=hashlib.sha256(src.encode()).hexdigest(),forks=rows)

if __name__=='__main__':
    source=Path(sys.argv[1])
    dest=Path(sys.argv[2]).resolve()
    assert dest.parent==R and dest.name.startswith('ch4_night_stair_')
    runs={x['run']:x for x in jl(anal/'classified.jsonl')}
    results=[audit(r,runs[r['run']])for r in jl(source/'paths.jsonl')]
    assert len(results)==7
    dest.mkdir()
    (dest/'branches.json').write_text(json.dumps(dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         simulator=hs.__file__,metrics=nav.__file__,traces=results),indent=2))
    for r in results:
        print(r['uid'],r['kind'],r['guard_steps'],r['forks'])
