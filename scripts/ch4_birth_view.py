"""Build an offline trajectory viewer for one completed live run. No server or model calls."""
import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def frames(folder, sem=None, replay=None, envelope=None, golden=None):
    active = folder/'active'
    run = json.loads((folder/'executed.json').read_bytes())
    files = {name: (folder/name).read_bytes() for name in ('prefix.jsonl', 'active/events.jsonl')}
    trace, events = [[json.loads(line) for line in buf.splitlines()] for buf in files.values()]
    obs = [e for e in events if e['event'] == 'obs']
    n = run['steps']
    actions = run['actions']
    check([e['t'] for e in obs] == [p['t'] for p in trace] == list(range(n)), 'missing observation')
    check(actions == [p['action'] for p in trace] and sha(bytes(actions)) == run['executed_sha256'],
          'actions differ')
    check(0 < n <= 500 and not 0 in actions[:-1] and (actions[-1] == 0 or n == 500), 'incomplete run')
    check(all(0 <= e['t'] < n for e in events), 'event outside trajectory')
    meta = folder/'birth.json'
    if meta.exists():
        check(json.loads(meta.read_bytes())['control'] == 'live_from_reset', 'not a live run')
    steps = [dict(x=o['xy'][0], y=o['xy'][1], yaw=o['yaw'], pitch=o['pitch'], a=a,
                  mode='原策略', labels=[], notes=[], boxes=len(o['boxes']), cloud=o['native_cloud'],
                  raw=[b[0] for b in o['boxes']])
             for o, a in zip(obs, actions)]
    metrics = run['metrics']['metrics']
    data = dict(uid=run['uid'], run=folder.name, metrics=metrics, seconds=run['seconds'], steps=steps,
                triggers=0, reviews=0, photos=0, missing=0, actionSha=run['executed_sha256'])
    if sem:
        s = json.loads(sem.read_bytes())
        check(s['uid'] == run['uid'] and s['steps'] == n and s['exit_code'] == 0 and
              s['goal_mapping']['aligned'] and s['reference_only'], 'wrong audit')
        for name, buf in files.items():
            check([v for k, v in s['inputs'].items() if k.replace(chr(92), '/').endswith('/'+name)]
                  == [sha(buf)], 'audit input hash differs for '+name)
        check(math.isclose(s['terminal'], metrics['distance_to_goal'], abs_tol=.001), 'audit terminal')
        data.update(path=s['path_m'], exact=s['n_rgb_exact'], checked=s['n_checked'])
        for row in s['rows']:
            st = steps[row['t']]
            if row['rgb_exact']:
                st['bounds'] = [v['bounds'] for v in row['goal_instances']]
            st['audit'] = dict(exact=row['rgb_exact'], distance=row['distance'],
                               targets=[[v['sid'], v['pixels']] for v in row['goal_instances']])

    def photo(t, path):
        st = steps[t]
        if not path.is_file():
            st['missing'] = True
            return
        raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as img:
            check((img.format, img.mode, img.size) == ('PNG', 'RGB', (640, 480)), 'unexpected image')
            rgb = img.tobytes()
        check(sha(str(('|u1', (1, 480, 640, 3))).encode()+rgb) == trace[t]['pre']['rgb'],
              f'RGB mismatch at t{t}')
        st['photo'] = 'data:image/png;base64,'+base64.b64encode(raw).decode('ascii')

    steps[0]['labels'].append('出生点')
    approved = False
    sent = {}
    requests = {}
    for e in events:
        key, t = e['event'], e['t']
        st = steps[t]
        label, note = st['labels'].append, st['notes'].append
        if key == 'override':
            check(e['action'] == actions[t], f'override mismatch at t{t}')
            st['mode'] = {'dock': '停靠', 'native': '视角调整'}.get(e['phase'], '复看')
        elif key == 'signal' and e['info'].get('folder'):
            label('尺寸估计')
            note('候选处理结果 '+e['info']['status'])
            name = Path(e['info']['folder']).name
            check(name not in ('', '.', '..'), 'signal directory')
            photo(t, active/'signal'/name/'current.png')
        elif key == 'trigger':
            data['triggers'] += 1
            label('启动复看')
            note(f"{e['track']} · 已关联 {e['points']:,} 个三维点")
        elif key == 'round':
            label(f"第 {e['rid']} 轮")
        elif key == 'exposure':
            check(Path(e['name']).name == e['name'], 'exposure name')
            label(e['slot']+' 站')
            st['initial'] = (e['projected'] or {}).get('bbox')
            note('拍摄检查通过' if e['check']['valid'] and e['projected'] else '拍摄检查未通过')
            photo(t, active/(e['name']+'.png'))
        elif key == 'station_failure':
            label(e['station']+' 站未通过')
            note(f"{e['station']} 站第 {e['attempt']} 次未通过 · {e['reason']}")
        elif key == 'budget_check':
            label('核对实例预算')
            track=e['track']
            if track:
                proof=e['proof'][track]
                note(f"{track} 已用 {proof['rounds']} 轮，中心差 {proof['gap']*100:.2f} cm")
                for h in proof['scores']:
                    if h['status']=='linked':
                        note(f"匹配 {h['matches']} 个历史单元，反向覆盖 {100*h['coverage'][1]:.1f}%")
            else:
                note('未唯一匹配历史实例')
        elif key == 'surface_certificate':
            label('复验取景')
            note(e['reason'] or '实测取景通过，仍需空间关联')
        elif key == 'deferred':
            note('暂缓复看 · '+str(e['reason']))
        elif key == 'review_request':
            requests[t] = e['views']
        elif key == 'association':
            label('空间关联')
            note('关联结果 '+e['evidence']['status'])
        elif key == 'semantic_request':
            data['reviews'] += 1
            views = requests[t]
            note('本次语义复核输入 '+ '、'.join(f"t{v['t']}" for v in views))
            for v in views:
                check(v['uid'] == run['uid'] and v['t'] <= t, 'view identity')
                sent[v['t']]=len(views)
        elif key == 'review':
            label('单图复核' if len(requests[t])==1 else '联合复核')
            note('语义判定 '+e['verdict'])
        elif key == 'early_confirmed':
            label('提前结束复看')
            note('转入目标接近，取消剩余站点 '+'、'.join(e['remaining']))
        elif key == 'early_deferred':
            note('尚未确认，继续原计划或重新规划 · '+e['reason'])
        elif key == 'return_to_native':
            label('交还原策略')
            note('原因 '+e['reason'])
        elif key == 'stand_check':
            note(f"到历史云 {e['legacy']['distance']:.3f} m · 到共同表面 {e['shared']['distance']:.3f} m")
        elif key == 'stop_approved':
            check(t == n-1 and actions[t] == 0 and e['phase'] == 'dock', 'stop authorization')
            approved = True
            photo(t, active/'stop.png')

    check(approved == (actions[-1] == 0 and steps[-1]['mode'] == '停靠'), 'inconsistent stop source')
    data['end'] = ('复看分支 STOP' if approved else '原策略 STOP') if actions[-1] == 0 else '预算耗尽'
    steps[-1]['labels'].append(data['end'])
    for t,k in sent.items():
        steps[t]['notes'].append('已送入单图语义复核' if k==1 else '已送入联合语义复核')
    entry = next((t for t,v in enumerate(steps) if v['cloud']), None)
    if entry is not None:
        steps[entry]['labels'].append('首次建立原生对象点云')
    if golden:
        record = json.loads(golden.read_bytes())
        check(record['actions']==actions and record['over'], 'wrong action replay')
        for t in record['collisions']:
            steps[t]['labels'].append('碰撞')
    if envelope:
        for group in json.loads(envelope.read_bytes()):
            stop = group['t']
            check(any(e['event']=='return_to_native' and e['t']==stop and
                      e['reason']=='final_geometry_reject' for e in events), 'no rejection')
            for v in group['views']:
                st = steps[v['t']]
                check(st['initial']==v['initial'], 'mismatched station')
                st['final'] = v['final']['bbox']
                if not v['final']['valid']:
                    st['labels'].append('最终投影越界')
                    st['notes'].append(f"t{stop} 更新后未通过整组几何检查")
                    steps[stop]['notes'].append(f"整组复核前拒绝 {v['slot']} 站 t{v['t']}")
    if replay:
        check(sem is not None and replay.is_dir(), 'missing replay audit')
        for t, st in enumerate(steps):
            path = replay/f't{t}.png'
            if path.is_file() and 'photo' not in st:
                check(st.get('audit',{}).get('exact'), 'unverified replay')
                photo(t,path)
                st['notes'].append('画面来自逐像素一致的独立回放')
                if not st['labels'] and st['boxes']:
                    st['labels'].append('检测')
    data['photos'] = sum('photo' in st for st in steps)
    data['missing'] = sum(bool(st.get('missing')) and 'photo' not in st for st in steps)
    return data


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>从出生点到终局 · BeliefMapNav</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f4;color:#193844;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:auto;padding:28px 3%}header{font-weight:700;color:#187269;letter-spacing:.04em}h1{font-size:clamp(21px,3vw,32px);margin:4px 0}
section{display:grid;grid-template-columns:5fr 6fr;gap:16px}article{margin-top:16px;padding:16px;background:white;border-radius:12px;min-width:0}
h2{font-size:16px;margin:0 0 8px}canvas,#photo{width:100%;display:block}canvas,.camera{border-radius:8px;background:#f3f7f8;aspect-ratio:4/3}
.camera{display:grid;place-items:center;overflow:hidden;color:#607783}#photo[hidden]{display:none}#photo{height:100%;object-fit:contain}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}button{cursor:pointer;font:inherit;font-size:14px;border:1px solid #cadae0;border-radius:7px;padding:6px 10px;color:inherit;background:#fff}
button:hover{background:#e6f3f2}button.selected,#play{background:#116b67;color:white;border-color:#116b67}input{flex:1;min-width:100px;accent-color:#116b67}
output{min-width:91px;text-align:right;font-weight:700}small,footer{display:block;font-size:13px;color:#516b75;margin-top:8px}#meta,#caption{margin-top:9px;font-weight:650}
#keys{max-height:155px;overflow:auto;padding:2px}#facts{font-size:16px}#audit{font-size:14px;color:#825024;margin-top:5px}i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:3px}
footer{overflow-wrap:anywhere}@media(max-width:760px){section{grid-template-columns:1fr;gap:0}article{margin-top:10px;padding:12px}canvas{max-height:300px;object-fit:contain}input{order:5;flex-basis:100%}}
.camera{position:relative}#overlay{position:absolute;inset:0;background:transparent;border-radius:0;pointer-events:none}
#keys{max-height:212px}.legend{display:flex;flex-wrap:wrap;gap:1em;font-size:13px;margin:8px 0;color:#3c525d}
.legend label{cursor:pointer}.legend input{min-width:0}
</style>
<main><header id="heading"></header><h1 id="title"></h1><div id="facts"></div>
<article><div class="row"><button id="play">播放</button><button id="prev">上一步</button><button id="next">下一步</button>
<input id="slider" type="range" min="0" step="1" aria-label="动作前的时间步"><output id="index"></output></div>
<small id="counts"></small></article>
<section><article><h2>机器人轨迹 · 动作前位姿</h2>
<canvas id="map" width="960" height="720" aria-label="出生点相对轨迹，箭头表示当前朝向"></canvas>
<small><i style="background:#287679"></i>原策略　<i style="background:#b7561a"></i>复看与视角调整　<i style="background:#6444a4"></i>停靠　浅灰为后续轨迹</small>
<div id="meta"></div><small id="position"></small></article>
<article><h2>当前步 RGB 与独立核查</h2><div class="camera"><img id="photo" hidden alt="本步机器人相机原图"><span id="empty"></span><canvas id="overlay" width="640" height="480"></canvas></div>
<div class="legend"><label><input type="checkbox" id="raw">橙 · 检测框</label>
<label><input type="checkbox" id="bounds">绿 · 可见目标标注</label>
<label><input type="checkbox" id="initial">蓝 · 拍摄时投影</label>
<label><input type="checkbox" id="final">红 · 最终投影</label></div><small id="span"></small>
<div id="caption"></div><div id="notes"></div><div id="audit"></div></article></section>
<article><h2>关键时刻</h2><label><input type="checkbox" id="keysonly" checked style="min-width:0">隐藏仅含普通检测的时刻</label><nav class="row" id="keys"></nav><small>单击任一时刻跳转。播放按动作序号前进，在关键时刻延长停留。仅展示与当前步散列匹配的画面。绿色框为事后可见像素的外接框，不参与控制。</small></article>
<footer id="foot"></footer></main>
<script>
const d=TRAJECTORY_JSON,s=d.steps,n=s.length,m=d.metrics,$=id=>document.getElementById(id);
const set=(id,text)=>{$(id).textContent=text},fmt=(x,k=2)=>x.toFixed(k);
set('heading','BeliefMapNav　/　'+d.uid+'　/　'+d.run);
set('title','从出生点到终局 · '+(m.success?'成功':'失败')+' · '+d.end);
set('facts',n+' 个动作　·　SPL '+fmt(m.spl,5)+'　·　终点到合法视点 '+fmt(m.distance_to_goal,5)+' m'+
    (d.path===undefined?'':'　·　路程 '+fmt(d.path)+' m')+'　·　用时 '+fmt(d.seconds/60,1)+' 分钟');
set('counts',(d.triggers?'启动复看 '+d.triggers+' 次':'未触发移动复看')+'　·　主动语义请求 '+d.reviews+' 次　·　已核对 '+d.photos+' 张画面'+
    (d.missing?'　·　缺少 '+d.missing+' 张实拍':'')+(d.checked===undefined?'':'　·　独立审计 RGB 一致 '+d.exact+'/'+d.checked+' 帧'));
set('foot','坐标单位为米，原点为出生点，向上为 x 正向，向左为 y 正向。轨迹只连接连续动作前的位置。'+
    (d.checked===undefined?'':'实例像素与合法视点距离来自事后审计。')+'动作序列 SHA-256　'+d.actionSha);
const ctx=$('map').getContext('2d'),lo=k=>Math.min(...s.map(v=>v[k])),hi=k=>Math.max(...s.map(v=>v[k]));
const scale=Math.min(812/Math.max(hi('y')-lo('y'),1),568/Math.max(hi('x')-lo('x'),1));
const xy=s.map(v=>[480+scale*((hi('y')+lo('y'))/2-v.y),360+scale*((hi('x')+lo('x'))/2-v.x)]);
const color=v=>v.mode==='原策略'?'#287679':v.mode==='停靠'?'#6444a4':'#b7561a';
function draw(t){
 ctx.clearRect(0,0,960,720);ctx.lineCap='round';
 function line(a,b,c,w){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke()}
 function dot([x,y],r,c){ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()}
 for(let i=t;i<n-1;i++)line(xy[i],xy[i+1],'#d3dfe2',6);
 for(let i=0;i<t;i++)line(xy[i],xy[i+1],color(s[i]),8);
 for(let i=0;i<=t;i++)if(s[i].photo){dot(xy[i],10,'white');dot(xy[i],7,color(s[i]))}
 ctx.font='bold 24px sans-serif';ctx.fillStyle='#1b414e';ctx.fillText('出生点',xy[0][0]-36,xy[0][1]-39);
 const unit=scale>160?.25:1;line([30,688],[30+scale*unit,688],'#45606b',4);ctx.fillText(unit+' m',42+scale*unit,696);
 const a=s[t].yaw*Math.PI/180;ctx.save();ctx.translate(...xy[t]);ctx.rotate(-a);dot([0,0],20,'white');dot([0,0],14,'#132f3a');
 ctx.beginPath();ctx.moveTo(-12,-14);ctx.lineTo(0,-34);ctx.lineTo(12,-14);ctx.fill();ctx.restore();
}
const names=['STOP','前进','左转','右转','抬头','低头'],slider=$('slider'),buttons=new Map();
let i=0,timer=null;slider.max=n-1;
function outline(p){
 const g=$('overlay').getContext('2d');g.clearRect(0,0,640,480);
 function box([x,y,r,b],color){
  g.strokeStyle=color;g.lineWidth=3;g.strokeRect(x,y,r-x,b-y)
 }
 if(!p.photo)return;
 if($('raw').checked)p.raw.forEach(z=>box(z,'#ff9400'));
 if($('initial').checked&&p.initial)box(p.initial,'#1485ff');
 if($('final').checked&&p.final)box(p.final,'#eb2655');
 if($('bounds').checked)(p.bounds||[]).forEach(z=>box(z,'#00b569'));
}
for(const k of ['raw','bounds','initial','final'])$(k).onchange=()=>outline(s[i]);
function show(t){
 i=Math.max(0,Math.min(n-1,t));const p=s[i];slider.value=i;set('index','t'+i+' / t'+(n-1));draw(i);
 set('meta',p.mode+' · '+names[p.a]+'　'+p.boxes+' 个候选框　'+(p.cloud?'已有原生对象点云':'暂无原生对象点云'));
 set('position','x '+fmt(p.x)+' m　y '+fmt(p.y)+' m　朝向 '+fmt(p.yaw,1)+'°　俯仰 '+fmt(p.pitch,1)+'°');
 const img=$('photo');img.hidden=!p.photo;$('empty').hidden=!!p.photo;
 if(p.photo){img.src=p.photo}else{img.removeAttribute('src');set('empty',p.missing?'该步照片文件缺失':'此步无可展示的实拍记录')}
 outline(p);set('span',p.final?'水平投影范围（像素）　拍摄时 '+fmt(p.initial[0])+' ～ '+fmt(p.initial[2])+'　最终 '+fmt(p.final[0])+' ～ '+fmt(p.final[2]):'');
 set('caption',p.labels.join(' · '));set('notes',p.notes.join('。'));
 const q=p.audit;set('audit',!q?'':!q.exact?'审计画面未完全匹配，隐藏实例统计。':'事后核对 · 距合法视点 '+fmt(q.distance,4)+' m · '+
   (q.targets.length?q.targets.map(([id,num])=>'实例 '+id+' 可见 '+num.toLocaleString()+' 像素').join('，'):'目标实例可见 0 像素'));
 buttons.forEach((b,k)=>b.classList.toggle('selected',k===i));
}
function pause(){clearTimeout(timer);timer=null;set('play','播放')}
function jump(t){pause();show(t)}
s.forEach((v,t)=>{if(v.labels.length){const b=document.createElement('button');b.textContent='t'+t+'  '+v.labels.join(' · ');b.onclick=()=>jump(t);$('keys').appendChild(b);buttons.set(t,b)}});
$('keysonly').onchange=()=>buttons.forEach((b,k)=>b.hidden=$('keysonly').checked&&s[k].labels.join('')==='检测');
$('keysonly').onchange();
function tick(){if(i===n-1)return pause();timer=setTimeout(()=>{show(i+1);tick()},buttons.has(i)&&!buttons.get(i).hidden?950:115)}
$('play').onclick=()=>{if(timer!==null)return pause();if(i===n-1)show(0);set('play','暂停');tick()};
$('prev').onclick=()=>jump(i-1);$('next').onclick=()=>jump(i+1);slider.oninput=()=>jump(Number(slider.value));show(n-1);
</script></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--sem', type=Path, help='ch4_review_semantics.py output for this run')
    ap.add_argument('--frames', type=Path, help='Optional matched camera export from the semantic audit')
    ap.add_argument('--envelope',type=Path)
    ap.add_argument('--golden',type=Path)
    args = ap.parse_args()
    data = frames(args.run_dir, args.sem, args.frames, args.envelope, args.golden)
    raw = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    with args.out.open('x', encoding='utf8') as f:
        f.write(PAGE.replace('TRAJECTORY_JSON', raw))
    print(data['uid'], data['end'], 'photos', data['photos'], 'missing', data['missing'])


if __name__ == '__main__':
    main()
