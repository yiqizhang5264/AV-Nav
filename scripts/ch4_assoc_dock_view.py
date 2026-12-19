"""Offline HTML handoff. Embed only verified native RGB files in a private, untracked output."""
import base64,hashlib,json,sys,math
from pathlib import Path
from PIL import Image


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def viewer(root):
    work=root/'ch4_assoc_dock_20261219a'
    d=work/'native01'
    ev=rows(d/'active/events.jsonl')
    get=lambda name:next(v for v in ev if v['event']==name)
    end=json.loads((work/'verify_native01/terminal.json').read_bytes())
    fault=json.loads((work/'wrong02/checked.json').read_bytes())
    assert end['final_rgb_exact'] and end['metrics']['success']==1 and end['approach']==[4,1,0]
    assert end['segment_sha']==fault['segment_sha'] and fault['reason']=='association_conflict'
    assert end['pointnav_in_trip']==40 and end['steps']==260 and not any(t>=end['fork'] for t in end['collisions'])
    assert end['visible_pixels']==63501 and abs(end['metrics']['distance_to_goal']-.058353)<1.e-5
    pics=[]
    for v in get('review_request')['views']:
        photo=root/'ch4_pose_fit_20261219a/verify09'/('t%d.png'%v['t'])
        with Image.open(photo) as im:assert hashlib.sha256(im.tobytes()).hexdigest()==v['rgb_sha256']
        pics.append(photo)
    assert [v['t'] for v in get('review_request')['views']]==[224,244,257]
    stop=work/'live02/stop.png'
    assert hashlib.sha256(stop.read_bytes()).hexdigest()=='212c7a8dbb6596bd2c1bd71ab0a8172f93d788214c8ed2c4948c5dc6fd5bf567'
    pics.append(stop)
    urls=['data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode() for p in pics]
    points={v['t']:v['xy'] for v in ev if v['event']=='obs'}
    positions={i:points[i] for i in [224,244,257,259]}
    def xy(pos):
        x,y=pos
        return (46+(x+3.4)*113,24+(-y-4.50)*105)
    def poly(values):
        return ' '.join('%.2f,%.2f'%xy(a) for a in values)
    markers=[]
    for idx,(t,loc) in enumerate(positions.items()):
        x,y=xy(loc)
        dx,dy=[(0,-17),(0,26),(19,9),(-38,-12)][idx]
        label=['A','B','C','STOP'][idx]
        markers.append(f'<g data-i="{idx}"><circle cx="{x}" cy="{y}" r="7"/><text x="{x+dx}" y="{y+dy}">{label}</text></g>')
    html=PAGE.replace('PHOTO_JSON',json.dumps(urls)).replace('ROUTE_POINTS',poly(points.values()))
    html=html.replace('END_POINTS',poly([positions[257],positions[259]])).replace('LABEL_MARKERS',''.join(markers))
    with (work/'dock.html').open('x',encoding='utf-8') as f:f.write(html)


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>沙发复看与实际停靠</title><style>
body{background:#eff3f4;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#1a3541;margin:0}
main{max-width:1140px;margin:auto;padding:34px 4%}h1{font-size:clamp(22px,3vw,32px);margin:6px 0}small{font-weight:650;letter-spacing:.05em;color:#296c6b}
p{margin:6px 0 15px}article{background:white;padding:20px;border-radius:14px;margin:17px auto}section{display:grid;grid-template-columns:1.5fr 1fr;gap:16px}
img,svg{display:block;width:100%;border-radius:8px}button{display:inline-block;margin:5px 6px 15px 0;cursor:pointer;border:1px solid #bccdce;border-radius:8px;padding:9px 14px;background:white;color:#164d58;font-size:15px}
button[aria-pressed=true]{background:#105660;color:white}svg{background:#f5f8f9}g{stroke:none;cursor:pointer;fill:#126963}circle{stroke:white;stroke-width:2}text{font-size:16px;text-anchor:middle;font-weight:700}g.on{fill:#bc4822}g.on circle{r:10px}
#caption{margin-top:14px}aside{font-size:14px;color:#4d666e}b{color:#0f6864}h2{font-size:18px;margin:4px 0} @media(max-width:780px){section{grid-template-columns:1fr}svg{max-height:310px}button{font-size:14px;padding:7px}}
</style><main><small>HM3Dv1　/　p53SfW6mjZe:42　/　第三轮与终局</small>
<h1>三站确认沙发后，机器人前进 0.25 m 并成功停靠</h1>
<p>t190 起恢复闭环控制　·　260 个动作含 STOP　·　总路程 25.62 m　·　SPL 0.2749</p>
<article><nav></nav><section><div><img id="shot" alt="机器人相机原图"><p id="caption"></p></div>
<div><svg viewBox="0 0 440 450" aria-label="实际行走轨迹"><polyline points="ROUTE_POINTS" fill="none" stroke="#739b9f" stroke-width="4" stroke-linejoin="round"/>
<polyline points="END_POINTS" fill="none" stroke="#bf5424" stroke-width="6" />LABEL_MARKERS</svg>
<aside>轨迹从 t191 的首份新观测开始，显示相对位置。橙色线段为最后一次前进。选择站点查看对应原图。</aside></div></section></article>
<article><h2>停靠验收</h2>
<p>历史点云距离 0.717 m，共同表面距离 0.716 m，朝向误差 5.18°。三维机身检查通过，t190 之后无碰撞。Habitat 在 STOP 后测得距合法观察位置 <b>0.05835 m</b>，低于 0.1 m 门限。</p>
<h2>错误关联对照</h2><p>仅把 A 掩膜换为床边区域，A–B 与 A–C 均冲突。系统在 t257 拒绝该组图像，未请求语义复核、未接近、未 STOP。</p>
<aside>t0 至 t189 复用已记录动作，只有 A、B、C 三张图送入联合复核。终局画面用于独立审核。该案例不用于估计全量成功率。</aside></article></main>
<script>
const photos=PHOTO_JSON, labels=['A · t224','B · t244','C · t257','STOP · t259'];
const info=['A 左边是床，复核对象为右侧浅蓝色家具。','B 从正面补充长座面、靠背和框架信息。','C 为本轮最后一张复核图。相机俯视 30°，沙发完整入画。Qwen 给出肯定结论。','停靠时已恢复水平视角。画面底边截到沙发，仍有 63,501 个目标像素可见。这张图未送入复核。'];
const nav=document.querySelector('nav'), groups=document.querySelectorAll('g');
function show(i){document.getElementById('shot').src=photos[i];document.getElementById('caption').textContent=info[i];groups.forEach((g,n)=>{g.classList.toggle('on',n===i);nav.children[n].setAttribute('aria-pressed',n===i)})}
labels.forEach((label,i)=>{let b=document.createElement('button');b.textContent=label;b.onclick=groups[i].onclick=()=>show(i);nav.appendChild(b)});show(3)
</script></html>"""

if __name__=='__main__':viewer(Path(sys.argv[1]))
