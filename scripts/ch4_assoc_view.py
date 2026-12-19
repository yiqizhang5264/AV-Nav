"""Make a standalone local viewer. Do not commit the HTML or evidence."""
from pathlib import Path
import hashlib,base64,json,sys
import numpy as np
from PIL import Image


def build(root,dest):
    base=root/'ch4_assoc_20261219a'
    audit=json.loads((base/'audit09.json').read_bytes())
    stats=json.loads((base/'geometry09/summary.json').read_bytes())['ordinary']
    sources={}
    def encode(path):
        return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    sources['old']=encode(root/'ch4_axis90_20261219a/verify03/t260.png')
    for k in 'ABC':
        v=audit['views'][k]
        p=root/'ch4_pose_fit_20261219a/verify09'/('t%d.png'%v['t'])
        with Image.open(p) as im:
            assert hashlib.sha256(im.tobytes()).hexdigest()==v['rgb_sha256']
        sources[k]=encode(p)
    data={}
    with np.load(base/'geometry09/samples.npz') as pairs:
        for key,info in stats['details'].items():
            p=pairs[key]
            assert len(p)==info['mask_matches']==audit['pairs'][key]['pairs']
            # Spread samples over the source image, without looking at labels.
            _,i=np.unique(p[:,:2]//22,axis=0,return_index=True)
            data[key]=dict(info=info,points=p[i].tolist(),exact=audit['pairs'][key]['both_target'])
    doc=PAGE.replace('DATA_JSON',json.dumps(data)).replace('PHOTOS_JSON',json.dumps(sources))
    with dest.open('x',encoding='utf-8') as f:f.write(doc)


PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>沙发实例关联 · 三站复看证据</title>
<style>
body{background:#f3f5f6;color:#142a35;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;margin:0}
main{max-width:1240px;margin:auto;padding:28px 3% 60px}small{color:#396973;font-weight:650;letter-spacing:.06em}
h1,h2,h3,p{margin:6px 0 12px}h1{font-size:clamp(21px,3vw,31px)}h2{font-size:21px}
section{background:white;border-radius:16px;padding:20px;margin:19px 0;box-shadow:0 1px 5px #203d4510}
p{color:#43606a}button{border:1px solid #b5c8cc;border-radius:7px;cursor:pointer;padding:8px 15px;margin:3px;font-size:15px;background:white;color:#164758}
button[aria-pressed=true]{color:white;background:#105765;border-color:#105765}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}img{display:block;width:100%;border-radius:8px}
.pic{position:relative}svg{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}label{display:inline-block;margin:8px}
#counts{display:flex;gap:22px;flex-wrap:wrap;margin:14px 0;color:#344956}b{color:#075661}
#coords{font-size:14px;background:#edf5f6;border-radius:6px;padding:8px 12px}figure{margin:0}figcaption{margin:6px 0}
@media(max-width:750px){.grid{grid-template-columns:1fr}section{padding:12px}}
</style><main><small>HM3Dv1　/　p53SfW6mjZe:42　/　09 组 · 第三轮</small>
<h1>哪一部分沙发在两个视角中都看得见？</h1>
<p>选择投影方向，移动鼠标或点按任一图上的青色标记，另一张图会同步突出对应位置。图上只画出部分匹配点，统计使用全部匹配。</p>
<section><div id="nav"></div><div id="counts"></div>
<div class="grid"><figure><div class="pic"><img id="left" alt="投影来源"><svg viewBox="0 0 640 480"></svg></div><figcaption id="lc"></figcaption></figure>
<figure><div class="pic"><img id="right" alt="投影目标"><svg viewBox="0 0 640 480"></svg></div><figcaption id="rc"></figcaption></figure></div>
<p id="coords"></p><label><input type="checkbox" checked id="dots"> 显示对应点</label>
<p>青点是独立实例掩膜与深度同时支持的对应点。黄色圆环表示当前选中位置。严格纯度由离线标注计算，要求两端都属于 561 号沙发，抱枕另计。图中标记未送入 Qwen。</p></section>
<section><h2>相机朝向相同，落点改变了取景</h2>
<div class="grid"><figure><img id="prev" alt="旧 C 点"><figcaption>原 C 点 · t260　右边缘有 199 个沙发像素，219 个顶点出框。</figcaption></figure>
<figure><img id="now" alt="新 C 点"><figcaption>新 C 点 · t257　四边均无沙发像素，1,165 个顶点全部入画。</figcaption></figure></div>
<p>两次均为偏航 120°、俯仰 −30°。两条轨迹独立计时。完整入画不保证没有遮挡，也不能直接证明实例身份。</p></section></main>
<script>
const data=DATA_JSON, pics=PHOTOS_JSON, by=id=>document.getElementById(id), times={A:224,B:244,C:257}, layers=Array.from(document.querySelectorAll('svg'));
by('prev').src=pics.old;by('now').src=pics.C;
let active,points,chosen=0;
function render(){
 let p=points[chosen];
 layers.forEach((svg,n)=>{
  let j=n*2;
  svg.innerHTML=by('dots').checked?points.map(q=>'<circle cx="'+(q[j]+.5)+'" cy="'+(q[j+1]+.5)+'" r="2.5" fill="#27faef" stroke="#034554" stroke-width=".9"/>').join('')+'<circle cx="'+(p[j]+.5)+'" cy="'+(p[j+1]+.5)+'" r="9" fill="none" stroke="black" stroke-width="5"/><circle cx="'+(p[j]+.5)+'" cy="'+(p[j+1]+.5)+'" r="9" fill="none" stroke="#ffd447" stroke-width="3"/>':'';
 });
 by('coords').textContent=by('dots').checked?'像素坐标　('+p[0]+', '+p[1]+')　→　('+p[2]+', '+p[3]+')　　图中抽样 '+points.length+' 对':'原始 RGB · 未叠加标记';
}
function select(k){
 active=k;let [a,b]=k.split('__'),v=data[k],s=v.info;
 points=v.points;chosen=Math.floor(points.length/2);
 by('left').src=pics[a];by('right').src=pics[b];
 by('lc').textContent='来源 · '+a+'　t'+times[a];by('rc').textContent='目标 · '+b+'　t'+times[b];
 by('counts').innerHTML='深度一致 <b>'+s.depth_matches+'</b> 落入掩膜 <b>'+s.mask_matches+'</b> 命中率 <b>'+(s.agreement*100).toFixed(1)+'%</b> 匹配体素 <b>'+s.matched_voxels+'</b> 严格纯度 <b>'+(100*v.exact/s.mask_matches).toFixed(2)+'%</b>';
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.value===k));render();
}
Object.keys(data).forEach(k=>{let b=document.createElement('button');b.textContent=k.replace('__',' → ');b.value=k;b.onclick=()=>select(k);by('nav').appendChild(b)});
layers.forEach((s,n)=>{s.onpointermove=s.onpointerdown=e=>{const r=s.getBoundingClientRect(),x=640*(e.clientX-r.left)/r.width,y=480*(e.clientY-r.top)/r.height;let best=Infinity,idx=0;points.forEach((p,i)=>{let d=Math.hypot(x-p[2*n],y-p[2*n+1]);if(d<best){best=d;idx=i}});if(chosen!==idx){chosen=idx;render()}}});
by('dots').onchange=render;select('A__C');
</script></html>"""

if __name__=='__main__':build(*map(Path,sys.argv[1:]))
