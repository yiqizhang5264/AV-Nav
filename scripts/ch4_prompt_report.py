"""Local audit viewer. All image bytes stay in a self-contained, offline report."""
import argparse
import base64
import csv
import hashlib
from html import escape as esc
import json
from pathlib import Path
import statistics
from collections import Counter


def load(p):
    return json.loads(p.read_bytes())


def group(r):
    if r['success']:
        return 'kept' if r['baseline'] else 'rescued'
    return 'lost' if r['baseline'] else 'bothfail'


GROUPS={'lost':'原成功后误停','kept':'两版均成功','rescued':'原失败后成功','bothfail':'两版均失败'}
VERDICTS={'positive':'肯定','negative':'否定','unknown':'待定','untrusted':'输出无效'}
LABELS={'view_1':'视角一','view_2':'视角二','view_3':'视角三','diagnostic_features':'辨识特征',
        'alternative':'备选类别','limitations':'尚看不清的部分或疑点','basis':'判断依据','conflict':'冲突','verdict':'模型结论'}
COLS=['episode','目标','组别','复核时间步','停止时间步','视角数','原提示词判定','新提示词模型输出','新提示词经规则判定',
      '原输入token','新输入token','原输出token','新输出token','原生成秒数','新生成秒数','合法目标像素数逐图','送审框面积逐图','框内像素最多的标注逐图','评估终距m','新版判断依据',
      '新版冲突','原回答','新回答','原请求sha256','新请求sha256','原图路径','新回执位置']
PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>主动复看 · 提示词配对重放</title>
<style>
*{box-sizing:border-box}body{font:15px/1.62 "Segoe UI","Microsoft YaHei",sans-serif;color:#1f3347;background:#f3f5f6;margin:0}
main{max-width:1230px;margin:auto;padding:26px 32px 80px}h1{font-size:29px;margin:5px 0 10px}h2{font-size:20px;margin:0}
.top{color:#3d635f;font-weight:650;letter-spacing:.07em}p{margin:8px 0}small,.note{color:#536673;font-size:13px}
table{width:100%;border-collapse:collapse;background:white;margin:18px 0 10px}th,td{padding:9px 12px;border-bottom:1px solid #dbe3e7;text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{background:#22374b;color:white;font-weight:500}
nav{display:flex;gap:9px;flex-wrap:wrap;align-items:center;position:sticky;top:0;z-index:3;padding:12px 0;background:#f3f5f6;border-bottom:1px solid #c3cfd7}
input,select,button{padding:8px;background:white;border:1px solid #a3b2bd;border-radius:4px;font:inherit;color:inherit}button,label,summary{cursor:pointer}#num{margin-left:auto}
article{background:white;border:1px solid #d5dfe4;border-radius:6px;margin:20px 0;padding:20px;break-inside:avoid}
.title{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}b{font-weight:600}
.g{background:#e1edf5;color:#254765;padding:4px 10px;border-radius:4px;font-size:14px}
.lost,.bothfail{background:#fcece3;color:#873b27}
.media,.answers{display:grid;align-items:start;gap:16px;grid-template-columns:repeat(2,minmax(0,1fr));margin:15px 0}
figure{margin:0}.frame{position:relative}.frame img{display:block;width:100%;height:auto}
.box{position:absolute;border:2px solid #ff2828}.nobox .box{display:none}
figcaption{padding:4px 0;color:#455968;font-size:13px}
.side{padding:15px 20px;background:#f3f6f7;border-left:3px solid #60778b}
.answer{padding-top:8px;border-top:2px solid #9cabb8;overflow-wrap:anywhere}
.answer.new{border-color:#276c66}.answer h3{font-size:16px;margin:2px 0 10px}
dl{display:grid;grid-template-columns:98px 1fr;gap:7px;margin:6px 0}dt{font-size:13px;color:#536673}dd{margin:0}
pre{font:13px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
details{padding:8px 0;border-top:1px solid #e2e7e8}summary{color:#225853}
@media(max-width:780px){main{padding:16px}.media,.answers{grid-template-columns:1fr}nav{position:static}article{padding:12px}th,td{padding:6px;font-size:12px}}
@media print{nav{display:none}article{break-before:page}.answer{font-size:12px}body{background:white}img{max-height:300px;object-fit:contain}}
</style></head><body><main>
<div class="top">HM3Dv1　/　IEAO-Nav　/　离线核验</div><h1>主动复看中的目标确认</h1>
<p>固定主任务前 386 集，选取复看分支直接发出停止动作的全部 39 集。每集重放最后一次授权停靠的请求，保持原图、框、位姿、空间关联、模型和判定规则一致。红框可隐藏，仅在本页标示原请求中的坐标。</p>
<p class="note">分组按 BeliefMapNav 与在线 IEAO-Nav 的实际终局划分。新版结果来自离线复核，没有继续执行后续动作。待定表示现有证据未能支持确认，不能视为成功挽救。</p>
"""
END = """<p id="empty" hidden>没有符合条件的记录。</p></main>
<script>
const get=id=>document.getElementById(id), all=[...document.querySelectorAll('article')];
function selectRows(){let n=0;const q=get("q").value.trim().toLowerCase();
for(const a of all){a.hidden=!a.dataset.id.includes(q)||['group','decision','views'].some(k=>get(k).value&&get(k).value!==a.dataset[k]);if(!a.hidden)n++}
get('num').textContent=n+' / '+all.length+' 集';get('empty').hidden=n!==0;
document.body.classList.toggle('nobox',!get('boxes').checked)}
document.querySelectorAll('nav input,nav select').forEach(x=>x.addEventListener('input',selectRows));
get('reset').onclick=()=>{for(const k of ['q','group','decision','views'])get(k).value='';get('boxes').checked=true;selectRows()};selectRows();
</script></body></html>"""


def nav():
    s='<nav><input id="q" placeholder="搜索场景、集号或目标" aria-label="搜索">'
    for k,name,d in [('group','所有组别',GROUPS),('decision','所有判定',VERDICTS),('views','所有视角',{'1':'单视角','2':'双视角','3':'三视角'})]:
        s+=f'<select id="{k}" aria-label="{name}"><option value="">{name}</option>'+''.join(
            f'<option value="{a}">{v}</option>' for a,v in d.items())+'</select>'
    return s+'<label><input type="checkbox" checked id="boxes">标示框</label><button id="reset">重置</button><span id="num"></span></nav>'


def counts(rows):
    return Counter(v['gate'] for v in rows)


def summary(rows):
    pos=[r for r in rows if r['success']]
    lost=[r for r in rows if group(r)=='lost']
    html='<table><thead><tr><th>原始在线结果</th><th>回合数</th><th>原版肯定</th><th>新版肯定</th><th>新版否定</th><th>新版待定</th><th>输出无效</th></tr></thead><tbody>'
    for name,sub in [('原成功后误停',lost),('两版均失败',[r for r in rows if group(r)=='bothfail']),('停车成功（合计）',pos)]:
        cnt=counts(sub)
        html+=f'<tr><td>{name}</td><td>{len(sub)}</td><td>{len(sub)}</td>'+''.join(f'<td>{cnt[x]}</td>' for x in VERDICTS)+'</tr>'
    html+='</tbody></table>'
    old,new=[sum(x[k] for x in rows) for k in ('old_tokens','tokens')]
    oi,ni=[statistics.mean(r[k] for r in rows) for k in ('old_input','input_tokens')]
    html+=f'<p>平均输出由 {old/len(rows):.1f} 变为 {new/len(rows):.1f} 个词元，平均输入由 {oi:.1f} 变为 {ni:.1f} 个词元。新版使用 192 个输出词元上限，原版为 1024。模型为 Qwen3.5-9B，关闭思考，温度与种子均为 0。</p>'
    html+='<p class="note">新判定经过原有一致性检查，可能与模型原始字段不同。标注来自事后 Habitat 同轨迹回放，仅统计框内像素。框可能包含背景或邻近物体，目标像素与导航成败、语义正确性需要分别判断。</p>'
    return html


def answer(title,obj,gate,tokens,css=''):
    s=f'<section class="answer {css}"><h3>{title} · {VERDICTS[gate]}　<small>{tokens} 词元</small></h3><dl>'
    for key,val in obj.items():
        s+=f'<dt>{esc(LABELS[key])}</dt><dd lang="en">{esc(str(val))}</dd>'
    return s+'</dl></section>'


def render(d,r,meta,gt):
    a=group(r)
    idx=r['index']
    html=f"""<article data-group="{a}" data-id="{esc(r['uid'].lower()+' '+r['target'])}" data-views="{r['views']}" data-decision="{r['gate']}">
    <div class="title"><h2>{esc(r['uid'])}　/　{esc(r['target'])}</h2><span class="g {a}">{GROUPS[a]}　·　新版{VERDICTS[r['gate']]}</span></div>
    <small>在线复核 t{r['t']}　｜　实际停止 t{r['stop']}　｜　{r['views']} 个指定视角</small><div class="media">"""
    boxes=[]
    if gt:
        assert gt['uid']==r['uid'] and gt['n_checked']==gt['n_rgb_exact']==r['views']
        assert gt['reference_only'] and gt['exit_code']==0
    assert len(meta['views'])==r['views']
    for i,v in enumerate(meta['views']):
        fn=Path(r['files'][i]).name
        raw=(d/'photos'/f'{idx}_{fn}').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['images'][i]
        data=base64.b64encode(raw).decode()
        l,t,rr,b=v['bbox']
        text=f"视角 {i+1}　t{v['t']}　"
        if gt:
            rec=next(w for w in gt['rows'] if w['t']==v['t'])
            assert rec['rgb_exact'] and rec['mae']==0
            box=rec['review_box']
            assert box['xyxy']==list(map(round,v['bbox']))
            if gt['goal_mapping']['aligned']:
                hits=sum(box['hits'].values())
                text+=f"合法目标 {hits:,}/{box['n']:,} 像素　"
            else:
                assert box['hits'] is None
                hits='NA'
                text+='实例编号未对齐，仅报告场景类别　'
            name=box['top'][0][1] or '未标注'
            tag=f"{name} ({box['top'][0][0]})"
            text+=f"最多标注 {tag}"
            boxes.append((hits,box['n'],tag))
        else:
            text+='缺少经核验的实例标注'
        html+=f"""<figure><div class="frame"><img loading="lazy" width="640" height="480" src="data:image/png;base64,{data}" alt="{esc(r['uid'])} t{v['t']}">
        <div class="box" style="left:{l/6.4}%;top:{t/4.8}%;width:{(rr-l)/6.4}%;height:{(b-t)/4.8}%"></div></div><figcaption>{esc(text)}</figcaption></figure>"""
    if r['views']==1:
        html+=f"""<div class="side"><h3>单视角复核</h3><p>模型只收到当前指定视点的一张图。历史三维证据由几何模块用于关联，不作为第二幅图输入。</p>
        <p>模型原始判定　{esc(r['answer'].get('verdict','无'))}<br>系统判定　{VERDICTS[r['gate']]}</p>"""
        if gt:html+=f"<p>实际停止时距合法目标视点 {gt['terminal']:.3f} m</p>"
        html+='</div>'
    html+='</div><div class="answers">'+answer('原提示词',r['old_result'],'positive',r['old_tokens'])+answer('简短提示词',r['answer'],r['gate'],r['tokens'],'new')+'</div>'
    for name,val in [('两版提示词',meta['old_instruction']+'\n\n—— 简短版 ——\n\n'+r['prompt']),
                     ('空间信息与原始记录',json.dumps(dict(views=meta['views'],images=r['files'],old_request_sha=r['old_request'],
                     new_request_sha=r['request_sha'],finish=r['finish'],geometry=gt['rows'] if gt else None),ensure_ascii=False,indent=2))]:
        html+=f'<details><summary>{name}</summary><pre>{esc(val)}</pre></details>'
    row=[r['uid'],r['target'],GROUPS[a],r['t'],r['stop'],r['views'],'positive',r['answer'].get('verdict'),r['gate'],r['old_input'],r['input_tokens'],r['old_tokens'],r['tokens'],
         round(r['old_seconds'],3),round(r['seconds'],3)]+[' | '.join(str(b[k]) for b in boxes) for k in range(3)]
    row+=[round(gt['terminal'],4) if gt else None,r['answer'].get('basis'),r['answer'].get('conflict'),json.dumps(r['old_result'],ensure_ascii=False),
          json.dumps(r['answer'],ensure_ascii=False),r['old_request'],r['request_sha'],' | '.join(r['files']),r['receipt']]
    assert len(COLS)==len(row)
    return html+'</article>',row

def audit(d,partial):
    meta={q['index']:q for q in (json.loads(x) for x in (d/'metadata.jsonl').read_bytes().splitlines())}
    costs={q['index']:q for q in (json.loads(x) for x in (d/'old_cost.jsonl').read_bytes().splitlines())}
    rows=[]
    for lane in sorted(d.glob('lane*')):
        if not lane.is_dir():
            continue
        c=load(lane/'cohort.json')
        for seq,base in enumerate(c['rows'],1):
            idx=base['index']
            f=lane/f'result_{idx:04d}.json'
            if not f.exists() and partial:
                continue
            r=load(f)
            assert all(r[k]==v for k,v in base.items()) and r['seq']==seq
            assert r['old_result']['verdict']=='positive'
            old=costs[idx]
            assert old['request']==r['old_request'] and old['images']==r['images']
            assert old['temperature']==old['seed']==0 and old['output_tokens']==r['old_tokens']
            r['old_input']=old['input_tokens']
            receipt=lane/f'call_{seq:03d}.json'
            raw=load(receipt)
            assert raw['images']==r['images'] and r['request_sha']==raw['request_sha']
            assert raw['reply']['model']=='Qwen/Qwen3.5-9B' and raw['temperature']==raw['seed']==0
            choice=raw['reply']['choices'][0]
            assert choice['finish_reason']==r['finish']
            if not r['error']:
                assert json.loads(choice['message']['content'])==r['answer']
            r['receipt']=str(receipt.relative_to(d))
            rows.append(r)
    assert len(set(v['uid'] for v in rows))==len(rows)
    if not partial:
        assert len(rows)==39 and sum(r['views'] for r in rows)==46
        assert Counter(group(v) for v in rows)==dict(lost=13,bothfail=8,kept=11,rescued=7)
    rows.sort(key=lambda r:(['lost','bothfail','kept','rescued'].index(group(r)),r['index']))
    return rows,meta


def main(d,partial):
    rows,meta=audit(d,partial)
    body=[PAGE,summary(rows),nav()]
    name='preview' if partial else 'paired39'
    with (d/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.writer(f)
        writer.writerow(COLS)
        for r in rows:
            idx=r['index']
            gt=d/'views'/f'{idx:04d}.json'
            block,cells=render(d,r,meta[idx],load(gt) if gt.exists() else None)
            body.append(block)
            writer.writerow(cells)
    (d/(name+'.html')).write_text('\n'.join(body+[END]),encoding='utf-8')
    print(len(rows),sum(r['views'] for r in rows))
    print(Counter((group(r),r['views'],r['gate']) for r in rows))
    print('raw to gate',Counter((r['answer'].get('verdict'),r['gate']) for r in rows))
    for k in ('input_tokens','old_input','tokens','old_tokens','seconds','old_seconds'):
        print(k,sum(r[k] for r in rows),statistics.mean(r[k] for r in rows),statistics.median(r[k] for r in rows))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--preview',action='store_true')
    a=ap.parse_args()
    main(a.folder,a.preview)
