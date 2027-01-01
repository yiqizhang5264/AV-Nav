"""Isolate PointNav-issued stops from policy-level stops. Read only terminal snippets."""
import argparse,math,os,re,time
from pathlib import Path
from ch4_night_floor import STEP,POLAR,read,logs,dump,ROOT

def tail(path,n=32768):
    with path.open('rb') as f:
        f.seek(max(0,os.stat(path).st_size-n))
        return f.read().decode(errors='replace')

def terminal(path,n):
    text=tail(path/'worker.log')
    last=list(STEP.finditer(text))[-1]
    if int(last[1])!=n-1 or last[2]!='navigate' or int(last[3])!=0:
        raise ValueError('missing navigate stop')
    polar=POLAR.search(text[:last.start()])
    if not polar:
        raise ValueError('missing polar')
    d=float(polar[2])
    theta=math.degrees(float(polar[1]))
    stats=read(path/'outcome.json')['metrics']['metrics']
    called=bool(stats['stop_called'])
    result=dict(controller=d,theta=theta,called=called,stairs=bool(stats['traveled_stairs']))
    if d>=1 or not called:
        cfg=(path/'hydra/.hydra/config.yaml').read_text()
        radius,=set(float(x) for x in re.findall(r'pointnav_stop_radius:\s*([0-9.]+)',cfg))
        policy=(path/'workspace/vlfm/policy/base_objectnav_policy.py').read_text()
        assert 'pointnav_action = self._pointnav(goal[:2], stop=True)' in policy
        assert 'action = self._pointnav_policy.act(obs_pointnav, masks, deterministic=True)' in policy
        result['radius']=radius
        result['local_stop']=d>=max(1,radius) and not called
    return result

def main(src,dest):
    if dest.parent!=ROOT or not dest.name.startswith('ch4_night_'):
        raise ValueError('new independent output needed')
    dest.mkdir()
    pop=logs(src/'classified.jsonl')
    checked=bad=0
    with (dest/'stops.jsonl').open('x')as writer,(dest/'errors.jsonl').open('x')as err:
        for x in pop:
            if not x['nav_stop']:
                continue
            try:
                details=terminal(Path(x['run']),x['steps'])
                record={k:x[k] for k in ('uid','kind','run','version','steps','distance','category','original',
                           'success','reason','mapped','kept','old_below','triggers','stop')}
                record.update(details)
                writer.write(dump(record)+'\n')
                checked+=1
            except Exception as exc:
                err.write(dump(dict(uid=x['uid'],kind=x['kind'],run=x['run'],error=repr(exc)))+'\n')
                bad+=1
            time.sleep(.015)
    print('checked',checked,'missing',bad,flush=True)
    (dest/'done.json').write_text(dump(dict(checked=checked,missing=bad)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    main(a.src,a.dest.resolve())
