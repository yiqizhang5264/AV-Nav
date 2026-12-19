"""Post-terminal diagnostics only. Export small derived measurements, no sensor frames."""
from pathlib import Path
import hashlib
import json
import argparse
import math
from ch4_oa_audit import compare, lines, read, require, T0, YAW, SID


def compact(root, dest):
    result = compare(root)
    for name, row in result['arms'].items():
        if row['issues']:
            raise RuntimeError((name, row['issues']))
        d = root/name
        e = lines(d/'active/events.jsonl')
        trace = lines(d/'prefix.jsonl')
        sem = read(root/('sem_'+name+'.json'))
        obs = [r for r in e if r['event']=='obs']
        checks = lines(d/'condition.jsonl')
        require(checks[0]==dict(arm=name, release=T0,sha256=hashlib.sha256((root/'condition.json').read_bytes()).hexdigest()),
                'wrong condition or arm')
        require(checks[-1]==dict(t=T0, released=True) and len(checks)==T0+2, 'wrong release')
        require([r['actual'] for r in checks[1:-1]]==[r['action'] for r in trace[:T0]],'different prefix')
        row['forced_changes'] = [r for r in checks[1:-1] if r['suggestion']!=r['actual']]
        row['prefix_sensor_hash'] = checks[0]['sha256']
        row['release_xy'] = obs[T0]['xy']
        row['first_object_map_t'] = next((r['t'] for r in obs if r['native_cloud']), None)
        row['first_after_release_cloud_t'] = next((r['t'] for r in obs[T0:] if r['native_cloud']), None)
        row['release_to_last_obs_m'] = sum(math.dist(u['xy'],v['xy']) for u,v in zip(obs[T0:], obs[T0+1:]))
        row['release_to_terminal_m'] = row['replay']['path_m'] - sum(
            math.dist(u['gps'],v['gps']) for u,v in zip(trace[:T0],trace[1:T0+1]))
        row['end_xy_before_action'] = obs[-1]['xy']
        row['last_action'] = trace[-1]['action']
        row['last_override'] = any(r['event']=='override' and r['t']==trace[-1]['t'] for r in e)
        row['path_xy'] = [[r['t'],*map(lambda x:round(x,5),r['xy'])] for i,r in enumerate(obs)
                          if i==T0 or i>T0 and math.dist(r['xy'],obs[i-1]['xy'])>1e-6]
        row['retries'] = (d/'worker.log').read_text(errors='replace').count('Retrying in')
        row['raw_semantic_hits'] = {}
        for r in sem['rows']:
            if r['t']>=T0 and any(b['hits'].get(str(SID),0)>0 for b in r['raw_boxes']):
                row['raw_semantic_hits'][r['t']]=[b['hits'].get(str(SID),0) for b in r['raw_boxes']]
        row['feature_history'] = []
        for r in e:
            if r['event']=='proposal':
                row['feature_history'].append(dict(t=r['t'],rid=r['rid'],arc_degrees=sum(
                    b-a for a,b in r['report'].get('arcs',[])), framed=r['report'].get('framed'),
                    eligible=r['report'].get('eligible'),room=r['report'].get('room_candidates')))
        row['exposure_history'] = [dict(t=r['t'],slot=r['slot'],reason=r['check']) for r in e if r['event']=='exposure']
        row['final_stop_distance_if_any'] = sem['terminal'] if row['last_action']==0 else None
        row['traj_files'] = {str(p.relative_to(d)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (d/'condition.jsonl', d/'active/events.jsonl', d/'prefix.jsonl',d/'executed.json',d/'final_result.txt')}
        row['post_action_count']=len(trace)-T0
        row['service_hash']={s:{k:v for k,v in r.items() if k in ('gpu','port','module_sha','model','launch_source')}
                             for folder in row['environment']['single']['service_snapshots']
                             for s,r in read(Path(folder)/'plan.json')['ports'].items()}
        row['stop_branch'] = 'no_stop' if row['last_action'] else ('active' if row['last_override'] else 'native')
        print(name, row['steps'],row['success'],row['spl'],row['replay']['path_m'],row['stop_branch'])
    with dest.open('x') as fp:
        json.dump(result,fp,ensure_ascii=False,allow_nan=False,indent=1)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    compact(args.root.resolve(),args.out)
