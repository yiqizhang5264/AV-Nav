"""Interactive after-the-fact inspection of a frozen review. No policy inputs."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from ch4_assoc_env import load, digest, check


def encode(b):
    return base64.b64encode(b).decode('ascii')


def collect(old, frames, trial, oracle):
    old_events=[json.loads(x) for x in (old/'run04/active/events.jsonl').read_bytes().splitlines()]
    audit,=[row for row in load(old/'audit_run04/envelope.json')]
    original=load(trial/'original.json')
    measured=load(trial/'new.json')
    surfaces,=[e for e in measured['log'] if e['event']=='surface_certificate']
    request,=[e for e in measured['log'] if e['event']=='review_request']
    check(original['status']=='final_geometry_reject' and surfaces['reason'] is None, 'wrong audit')
    tests=load(oracle/'leave_class_out.json')
    poses=load(oracle/'poses/results.json')
    check(tests['inputs']==[digest(p) for p in
          [frames/'rebuild.json',trial/'new.json',oracle/'poses/results.json']],'wrong ablation inputs')
    output=[]
    for v,shot in zip(audit['views'],request['views']):
        t=v['t']
        k=v['slot']
        check(t==shot['t']==tests['views'][k]['t'] and k==shot['station'],'station mismatch')
        name=f't{t}'
        ar=oracle/'poses/offline_instances'/(name+'.npz')
        info=poses['branches'][name]
        check(digest(ar)==info['instance_archive_sha256'],'wrong labels')
        image=old/'run04/active'/(v['photo']+'.png')
        with np.load(frames/(name+'.npz')) as a,np.load(ar) as y:
            labels=y['labels']
            mask,=a['masks']
            pillows=[int(s) for s,n in info['visible_categories'].items() if n=='pillow']
            independent=labels==poses['instance']
            attached=mask&np.isin(labels,pillows)
            check(int(attached.sum())==tests['views'][k]['extras']['pillow'],'wrong pixels')
            layers=[encode(np.packbits(m).tobytes()) for m in (mask,independent,attached)]
        output.append(dict(t=t,station=k,url='data:image/png;base64,'+encode(image.read_bytes()),
           layers=layers,pillow=int(attached.sum()),mask=int(mask.sum()),valid=v['final']['valid'],
           actual=shot['bbox'],obb=v['final']['bbox']))
    check(len(output)==len(request['views'])==len(audit['views']),'incomplete audit')
    budget=load(trial/'budget.json')
    first=budget['checks'][0]
    proof=next(e for e in budget['log'] if e['event']=='budget_check')['proof'][first['new'][0]]
    motion=[x['xy'] for x in old_events if x['event']=='obs' and x['t'] in (budget['release'],first['t'])]
    return dict(views=output,trial=first,proof=proof,motion=float(np.linalg.norm(np.subtract(*motion))),
                conditions=tests['conditions'],stage=measured['status'],uid=poses['uid'])


PAGE="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>复看机制核查</title>
<style>
*{box-sizing:border-box}body{background:#eff4f4;color:#183e45;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;margin:auto;max-width:1330px;padding:3%}
h1{font-size:clamp(22px,3vw,34px);letter-spacing:-.02em}h2{font-size:18px;margin:0 0 10px}
article,section{background:white;border-radius:14px;padding:18px;margin:12px 0}
section{padding:12px;min-width:0;margin:0}small{font-size:13px;color:#485c65}strong{color:#057467}
#cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
canvas{width:100%;display:block;aspect-ratio:4/3;border-radius:6px;background:#edf2f4}
label{cursor:pointer;margin:3px 14px 3px 0;display:inline-block}input{accent-color:#067166}
table{border-collapse:collapse;margin-top:16px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:7px 14px;text-align:right;border-bottom:1px solid #e4ebeb}td:first-child,th:first-child{text-align:left}
.warn{color:#9a4219}.scroll{overflow:auto}p{margin:8px 0}header{font-weight:700;color:#267269}
@media(max-width:840px){#cards{grid-template-columns:1fr}}
</style><header id="heading"></header><h1>同一张沙发的复看预算与三站取景</h1>
<article><h2>1　旧轨迹下的再次触发</h2><div id="idCheck"></div></article>
<article><h2>2　独立检查旧轨迹中第二个编号拍到的三站画面</h2>
<p>阻止重复启动后不会沿原动作得到这组三站。以下保留原有相机、深度和照片，单独比较两套取景检查。红色虚线框的画外部分无法在画布上显示。</p>
<label><input type="checkbox" id="obb" checked>红 · 更新后的包围盒投影</label>
<label><input type="checkbox" id="box" checked>蓝 · 实测表面外接框</label>
<label><input type="checkbox" id="m">青 · 分割掩膜</label>
<label><input type="checkbox" id="g">绿 · 真值沙发</label>
<label><input type="checkbox" id="p">橙 · 掩膜包含的抱枕</label></article>
<div id="cards"></div>
<article><h2>3　取景与空间关联分别判断</h2>
<p>三站实测表面均在画面内。保持三维点和深度对应的判据不变，逐项干预分割掩膜。列名按实际站点标记。低于 60% 的方向以棕色标出。完整关联还要求三维覆盖、自由空间一致性和双向连通。</p>
<div class="scroll"><table id="links"></table></div>
<small>除原掩膜外，所有行都使用了离线实例真值。连通只表示允许进入下一层检查，不代表类别成立、成功停靠或提升成功率。</small></article>
<script>
const d=DATA_JSON,$=id=>document.getElementById(id),fmt=x=>x.toFixed(2),proof=d.proof,score=proof.scores[0];
$('heading').textContent=d.uid+'　/　旧轨迹固定输入审计';
$('idCheck').textContent='t'+d.trial.t+'　机器人移动 '+fmt(d.motion)+' m，估计中心变化 '+fmt(100*proof.gap)+' cm。旧规则分配了新编号。当前保留 '+score.source+' 个历史单元，匹配 '+score.matches+' 个，当前表面反向覆盖 '+fmt(100*score.coverage[1])+'%。继承 '+proof.rounds+' 轮记录，阻止重复启动。';
for(const v of d.views){
 const card=document.createElement('section');$('cards').appendChild(card);
 card.innerHTML='<h2>'+v.station+' 站 · t'+v.t+'</h2><canvas width="640" height="480"></canvas><p class="'+(v.valid?'':'warn')+'">旧投影横向 '+fmt(v.obb[0])+' ～ '+fmt(v.obb[2])+' px · '+(v.valid?'画内':'越界')+'</p><strong>实测横向 '+v.actual[0]+' ～ '+v.actual[2]+' px</strong><br><small>掩膜中的抱枕占比 '+fmt(100*v.pillow/v.mask)+'%</small>';
 const g=card.querySelector('canvas').getContext('2d'),img=new Image();
 const masks=v.layers.map(s=>atob(s));
 function rect([l,t,r,b],color,dashed){
   g.strokeStyle=color;g.lineWidth=3;g.setLineDash(dashed?[10,6]:[]);g.strokeRect(l,t,r-l,b-t)
 }
 function paint(){
   if(!img.naturalWidth)return;
   g.drawImage(img,0,0);
   for(const [k,id,color] of [[0,'m','#00c2ff'],[1,'g','#35d878'],[2,'p','#ff9000']]){
    if(!$(id).checked)continue;
    const layer=document.createElement('canvas');layer.width=640;layer.height=480;
    const ctx=layer.getContext('2d'),im=ctx.createImageData(640,480);
    for(let j=0;j<640*480;j++)if(masks[k].charCodeAt(j>>3)&(128>>(j&7))){
     let pos=4*j;
     for(let h=0;h<3;h++)im.data[pos+h]=parseInt(color.slice(2*h+1,2*h+3),16);
     im.data[pos+3]=135;
    }ctx.putImageData(im,0,0);g.drawImage(layer,0,0)
   }
   if($('box').checked)rect(v.actual,'#146dec',false);
   if($('obb').checked)rect(v.obb,'#ef364e',true);
 }
 for(const id of ['box','obb','m','g','p'])$(id).addEventListener('input',paint);
 img.onload=paint;img.src=v.url;
}
const dirs=['A__C','B__C','C__A','C__B','A__B','B__A'];
$('links').innerHTML='<tr><th>离线条件</th>'+dirs.map(k=>'<th>'+k.replace('__',' → ')+'</th>').join('')+'<th>空间关联</th></tr>';
for(const [key,text]of Object.entries({original:'原掩膜',remove_pillow:'三站剔除抱枕',remove_bed:'三站剔除床',remove_pillow_A:'仅 A 剔除抱枕',remove_pillow_B:'仅 B 剔除抱枕',remove_pillow_C:'仅 C 剔除抱枕',all_oracle:'三站真值掩膜'})){
 const row=d.conditions[key];$('links').insertAdjacentHTML('beforeend','<tr><td>'+text+'</td>'+dirs.map(k=>'<td class="'+(row.agreement[k]<.60?'warn':'')+'">'+fmt(100*row.agreement[k])+'%</td>').join('')+'<td>'+(row.status=='linked'?'连通':'未通过')+'</td></tr>')
}
</script></html>"""


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['old','frames','trial','oracle','out']:
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    data=collect(a.old,a.frames,a.trial,a.oracle)
    with a.out.open('x',encoding='utf8') as f:
        f.write(PAGE.replace('DATA_JSON',json.dumps(data,allow_nan=False).replace('<',r'\u003c')))
