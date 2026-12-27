"""Cross-check paired B/C evidence. Requires the immutable prior report directory."""
import argparse
import base64
import csv
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path
import statistics

import ch4_blind_review as blind
import ch4_blind_geometry as geo
import ch4_prompt_report as old
import ch4_blind_control as control
from ch4_blind_branch import replay

load=old.load
grp=old.group
VER=old.VERDICTS
groups=dict(lost='原成功后误停',kept='两种导航均成功',rescued='原失败后成功',bothfail='两种导航均失败')
reasons={'already_unknown':'B 组已待定','no_competing_furniture':'未出现需要比较横向结构的家具类别对',
         'axis_unreliable':'几何轴缺乏可靠支持','insufficient_span':'观测跨度不足','sufficient_span':'观测跨度通过检查','invalid':'模型输出无效'}
def byuid(f):
    data=list(map(json.loads,f.read_bytes().splitlines()))
    assert len(data)==len({r['uid'] for r in data})==39
    return {x['uid']:x for x in data}

def append_control(r,body,folder,plan):
    lane=folder/('lane%d'%r['lane'])
    n=r['seq']
    co=load(lane/'cohort.json')
    assert co['commit'].startswith('4bd2a1c') and load(lane/'released.json')['requests']==13
    cfg=load(lane/'plan.json')
    assert all(cfg[k]==v for k,v in plan.items() if k!='port')
    rc=load(lane/f"result_{r['index']:04d}.json")
    assert all(rc[k]==v for k,v in co['rows'][n-1].items()) and rc['seq']==n
    assert rc['blind_sha']==r['request_sha'] and rc['uid']==r['uid'] and rc['target']==r['target']
    cv=load(lane/f'call_{n:03d}.json')
    assert cv['images']==rc['images']==r['images'] and cv['temperature']==cv['seed']==0
    assert cv['reply']['model']==body['model'] and cv['kind']=='object_name'
    body=control.visible(body,r['target'])
    assert hashlib.sha256(json.dumps(body,allow_nan=False).encode()).hexdigest()==rc['request_sha']==cv['request_sha']
    assert rc['prompt']==body['messages'][0]['content'][0]['text']
    assert cv['reply']['choices'][0]['finish_reason']==rc['finish']=='stop' and not rc['error']
    assert json.loads(cv['reply']['choices'][0]['message']['content'])==rc['answer']
    assert blind.match(rc['answer'],r['target'])==rc['gate']
    r.update(V=rc['gate'],disclosed=rc['answer'],disclosed_sha=rc['request_sha'])

def run(d,src,partial=False,controls=False):
    pairs=byuid(d/'support.jsonl')
    meta=byuid(d/'review_meta.jsonl')
    org,_=old.audit(src,False)
    previous={r['uid']:r for r in org}
    results=[]
    for i in range(3):
        lane=d/('lane%d'%i)
        co=load(lane/'cohort.json')
        plan=load(lane/'plan.json')
        assert plan['backend']=='cpu' and plan['dtype']=='bf16'
        assert co['commit'].startswith('2e71e7d') and co['policy'].startswith('861a8f8')
        assert co['ledger_sha']==load(src/'lane0/cohort.json')['ledger_sha']
        if not partial:assert load(lane/'released.json')['requests']==len(co['rows'])==13
        for j,base in enumerate(co['rows'],1):
            f=lane/f"result_{base['index']:04d}.json"
            if partial and not f.exists():continue
            r=load(f)
            uid=r['uid']
            g,t,a=pairs[uid],meta[uid],previous[uid]
            assert all(r[k]==v for k,v in base.items()) and r['seq']==j
            assert all(r[k]==a[k] for k in ('uid','target','index','t','stop','success','baseline','files','images','old_result'))
            assert r['previous_request']==a['request_sha'] and r['previous_gate']==a['gate']
            assert g['request_sha']==r['old_request']==a['old_request'] and t['send']==g['review_t']==r['t']
            assert [w['t'] for w in t['views']]==g['view_t'] and t['idx']==g['index']==r['index']
            call=load(lane/f'call_{j:03d}.json')
            assert call['request_sha']==r['request_sha'] and call['images']==r['images']
            assert call['temperature']==call['seed']==0 and call['kind']=='object_name'
            assert call['reply']['model']=='Qwen/Qwen3.5-9B'
            assert call['reply']['choices'][0]['finish_reason']==r['finish']
            if not r['error']:assert json.loads(call['reply']['choices'][0]['message']['content'])==r['answer']
            assert r['tokens']==call['completion_tokens']
            # Rebuild exact blind request from the previous report on another machine.
            parts=[dict(type='text',text=a['prompt'])]
            photos=[]
            for w,p,h in zip(t['views'],r['files'],r['images']):
                raw=(src/'photos'/(str(r['index'])+'_'+Path(p).name)).read_bytes()
                assert hashlib.sha256(raw).hexdigest()==h
                photos.append(base64.b64encode(raw).decode())
                parts.append(dict(type='text',text=json.dumps(dict(view=len(photos),pose=w['pose'],bbox=w['bbox']))))
                parts.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+photos[-1])))
            body=blind.blind(dict(model=call['reply']['model'],messages=[dict(content=parts)]))
            assert hashlib.sha256(json.dumps(body,allow_nan=False).encode()).hexdigest()==r['request_sha']
            assert len(photos)==r['views']
            ans=r['answer']
            verdict=geo.decide(ans,r['target'],g)
            assert r['gate']==verdict['b']
            variants={k:geo.decide(ans,r['target'],g,k)['c'] for k in ('low','mode','high','box')}
            # Offline ground truth is attached only after the two decisions.
            gt=load(src/'views'/('%04d.json'%r['index']))
            assert gt['uid']==uid and gt['n_rgb_exact']==gt['n_checked']==r['views']
            for w in t['views']:
                x=next(z for z in gt['rows'] if z['t']==w['t'])
                assert x['mae']==0 and x['review_box']['xyxy']==list(map(round,w['bbox']))
            r.update(geometry=g,meta=t,decision=verdict,variants=variants,gt=gt,photos=photos,
                     B=verdict['b'],C=verdict['c'],V2=r['previous_gate'],A='positive',lane=i)
            if controls:append_control(r,body,d/'visible_control',plan)
            r['branches']={k:replay(r,r[k]) for k in ('A','V2','V','B','C') if k in r}
            results.append(r)
    if not partial:
        assert len(results)==len(set(r['uid']for r in results))==39 and sum(r['views'] for r in results)==46
    return sorted(results,key=lambda r:(['lost','rescued','kept','bothfail'].index(grp(r)),r['B']=='positive',r['index']))

def totals(results):
    for name,func in [('误停',lambda r:grp(r)=='lost'),('成功',lambda r:r['success']),
                     ('成功保持',lambda r:grp(r)=='kept'),('失败转成功',lambda r:grp(r)=='rescued'),
                     ('均失败',lambda r:grp(r)=='bothfail')]:
        rows=[r for r in results if func(r)]
        yield name,rows

def split(rows,k):
    cnt=Counter(r[k]for r in rows)
    return ' / '.join(str(cnt[v]) for v in ('positive','negative','unknown'))

def report_header(results):
    intro="""<div class="top">HM3Dv1　/　IEAO-Nav　/　离线复核</div>
<h1>隐藏搜索目标后，模型辨认出了什么？</h1>
<p>按原始在线结果分组。A 为历史复核，简短版仍提供目标名称，B 让模型独立识别物体，C 复用 B 的回答并检查三维结构。表格中依次为<b>肯定 / 否定 / 待定</b>的回合数。</p>"""
    h=old.PAGE.split('<div class="top">')[0]+intro
    control_col='V' in results[0]
    if control_col:
        h+='<p class="note">同格式对照与 B 组的唯一区别是给模型多一行导航目标，类别词表和匹配规则相同。所有模型判断均保留原文。</p>'
    h+='<table><thead><tr><th>组别</th><th>集数</th><th>A 原版</th><th>简短版</th>'+('<th>同格式给目标</th>' if control_col else '')+'<th>B 隐藏目标</th><th>C 三维检查</th></tr></thead><tbody>'
    for label,rows in totals(results):
        h+=f'<tr><td>{label}</td><td>{len(rows)}</td>'+''.join('<td>'+split(rows,k)+'</td>' for k in ('A','V2','V','B','C') if k in results[0])+'</tr>'
    h+='''</tbody></table><p class="note">“成功”包含“成功保持”和“失败转成功”。本次只比较已授权停靠的请求，未从新决策继续导航。否定或待定不会自动恢复导航成功。早期复核未通过时，两者都将继续当前流程。红框仅在报告中绘制，模型收到原图和坐标。</p>
<details><summary>如何解释三维检查</summary><p>使用复核时已累积的历史点云，按当前物体横轴和纵轴投影，取 0.5% 至 99.5% 分位数之间的跨度。用几何先验众数作参考，沿用现有包围盒拟合中的 65% 横向、35% 纵向标准，检查结构覆盖。该比例不能当作可见表面占比。先验可受搜索目标影响，仅供检查。</p>
<p>当主类别与搜索目标或主类别与备选类别构成易混家具对，且几何轴不可靠或跨度不足时，C 将 B 的明确判断改为待定。其余情况保留 B。实例真值仅用于事后审计，没有送给模型或判断规则。</p></details>'''
    return h+old.nav().replace('两版均成功','两种导航均成功').replace('两版均失败','两种导航均失败').replace('所有判定','C 组判定').replace('<label>',"""<select id="change"><option value="">所有变化</option><option value="defer">C 改为待定</option><option value="risk">成功失去确认</option><option value="block">误停未再确认</option><option value="end">原最终复核</option><option value="switch">告知目标后判定变化</option></select><label>""")
def make_answer(name,items):
    return '<section class="answer new"><h3>'+name+'</h3><dl>'+''.join('<dt>'+esc(k)+'</dt><dd>'+esc(v)+'</dd>'for k,v in items)+'</dl></section>'
def esc(x):return escape(str(x))
def show(r):
    g,t,a,gt,v=r['geometry'],r['meta'],r['answer'],r['gt'],r['decision']
    def verdict(k):return VER[r[k]]
    timing='提前确认' if t['early'] else '本轮最终复核'
    states=[]
    if 'V' in r and r['V']!=r['B']:states.append('switch')
    if r['C']!=r['B']:states.append('defer')
    if r['success'] and r['B']!='positive':states.append('risk')
    if grp(r)=='lost' and r['B']!='positive':states.append('block')
    if not t['early']:states.append('end')
    search=(r['uid']+' '+r['target']+' '+a.get('category','')).lower()
    h=f"""<article data-group="{grp(r)}" data-id="{esc(search)}" data-views="{r['views']}" data-change="{' '.join(states)}" data-decision="{r['C']}">
<div class="title"><h2>{r['uid']}　/　{r['target']}</h2><span class="g {grp(r)}">{groups[grp(r)]}　·　B {verdict('B')}　→　C {verdict('C')}</span></div>
<small>原始轨迹　{timing} t{r['t']}　｜　停止 t{r['stop']}　｜　停靠终距 {gt['terminal']:.3f} m　｜　简短版{verdict('V2')}</small><div class="media">"""
    tags=[]
    for img,w in zip(r['photos'],t['views']):
        l,u,b,y=w['bbox']
        box=next(z for z in gt['rows'] if z['t']==w['t'])['review_box']
        pix=sum(box['hits'].values()) if box['hits'] is not None else 'NA'
        top=box['top'][0]
        txt=f"t{w['t']}　合法实例 {pix}/{box['n']} 像素　最多标注 {top[1]} #{top[0]}"
        tags.append(txt)
        h+=f"""<figure><div class="frame"><img loading="lazy" width="640" height="480" src="data:image/png;base64,{img}" alt="{r['uid']}">
        <div class="box" style="left:{l/6.4}%;top:{u/4.8}%;width:{(b-l)/6.4}%;height:{(y-u)/4.8}%"></div></div><figcaption>{esc(txt)}</figcaption></figure>"""
    def pair(vals):return ' × '.join(f'{x:.2f}'for x in vals)+' m'
    fra=' / '.join(f'{x:.1%}'for x in g['mode']['fraction'])
    info=[('历史点数',g['n_history']),('共享点数',g['n_shared']),('实测横纵跨度',pair(g['spans_m'])),('先验参考',pair(g['mode']['reference'])),('跨度比例',fra),('C 组处理',reasons[v['reason']])]
    geom='<div class="side">'+make_answer('复核时的三维证据',info)+'</div>'
    h+=(geom if r['views']==1 else '')+'</div>'
    if r['views']>1:h+=geom
    h+='<div class="answers">'+make_answer('A　目标已知',[('原始描述',r['old_result']['view_1']),('特征',r['old_result']['diagnostic_features']),('原判定','肯定'),('简短版描述',r['previous_answer']['view_1']),('简短版判定',verdict('V2'))])
    h+=make_answer('B　隐藏目标',[('辨认类别',a.get('category')),('可见特征',a.get('features')),('备选类别',a.get('alternative')),('局限',a.get('limitations')),('依据是否充分',a.get('evidence')),('是否冲突',a.get('conflict')),('策略判定',verdict('B'))])+'</div>'
    names={'approach':'进入接近与停靠流程','normal_station':'回到站点处理，允许重规划或继续观测','finish_semantic_negative':'结束本次复看并登记负面证据','finish_semantic_unknown':'结束本次复看，不作明确判负'}
    if 'V' in r:
        h+='<p><b>同格式给目标</b>　'+esc(r['disclosed']['category'])+' · '+verdict('V')+'　'+esc(r['disclosed']['features'])+'</p>'
    h+='<p><b>控制分支回放</b>　B '+names[r['branches']['B']]+'　｜　C '+names[r['branches']['C']]+'</p>'
    h+='<details><summary>原始回答、盲辨提示词及证据路径</summary><pre>'+esc(json.dumps(dict(A=r['old_result'],short=r['previous_answer'],visible=r.get('disclosed'),B=a,C=v,branches=r['branches'],geometry=g,request_sha=r['request_sha'],meta=t),ensure_ascii=False,indent=2))+'</pre><pre>'+esc(r['prompt'])+'</pre></details></article>'
    csvrow=dict(回合=r['uid'],目标=r['target'],在线分组=groups[grp(r)],复核阶段=timing,复核步=r['t'],停止步=r['stop'],原剩余站点=' '.join(t['remaining']),视角数=r['views'],
                A原版=r['A'],简短版=r['V2'],B盲辨=r['B'],C几何=r['C'],模型类别=a.get('category'),映射类别=v.get('primary'),备选类别=a.get('alternative'),
                视觉特征=a.get('features'),局限=a.get('limitations'),充分性=a.get('evidence'),冲突=a.get('conflict'),C判断依据=reasons[v['reason']],
                历史点数=g['n_history'],共享点数=g['n_shared'],实测横向米=g['spans_m'][0],实测纵向米=g['spans_m'][1],
                先验横向米=g['mode']['reference'][0],先验纵向米=g['mode']['reference'][1],横向比例=g['mode']['fraction'][0],纵向比例=g['mode']['fraction'][1],
                轴可靠=g['prior_axis_reliable'],包围盒重拟合=g['refitted'],方向观测数=g['axis_obs'],使用先验下界=r['variants']['low'],使用先验上界=r['variants']['high'],使用在线框=r['variants']['box'],
                事后真值=' | '.join(tags),原终距米=gt['terminal'],输入词元=r['input_tokens'],输出词元=r['tokens'],生成秒数=r['seconds'],历史日志=g['log'],B请求哈希=r['request_sha'],回执="lane%d/call_%03d.json"%(r['lane'],r['seq']))
    csvrow.update(B分支=r['branches']['B'],C分支=r['branches']['C'],原始回答=json.dumps(r['old_result']),简短版回答=json.dumps(r['previous_answer']))
    if 'V' in r:
        csvrow.update(同格式给目标=r['V'],给目标后识别类别=r['disclosed']['category'],给目标后完整回答=json.dumps(r['disclosed']),给目标后分支=r['branches']['V'],同格式对照哈希=r['disclosed_sha'])
    return h,csvrow

def write_report(rows,d,partial=False):
    name='paired_with_control' if 'V' in rows[0] else ('preview' if partial else 'audit39')
    h=[report_header(rows)]
    with (d/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as out:
        for i,r in enumerate(rows):
            part,cells=show(r)
            h.append(part)
            if not i:
                writer=csv.DictWriter(out,fieldnames=list(cells))
                writer.writeheader()
            writer.writerow(cells)
    js=old.END.replace("a.hidden=!a.dataset.id.includes(q)",'''a.hidden=!!(get("change").value&&!a.dataset.change.split(" ").includes(get("change").value))||!a.dataset.id.includes(q)''').replace("['q','group','decision','views']","['q','group','decision','views','change']")
    (d/(name+'.html')).write_text('\n'.join(h+[js]),encoding='utf8')
    print('N',len(rows),'RGB',sum(r['views'] for r in rows))
    print(Counter((grp(r),r['B'],r['C'],r['meta']['early']) for r in rows))
    print('Variants',[(v,dict(Counter((r['success'],r['variants'][v]) for r in rows)))for v in ('low','mode','high','box')])
    print('Model',Counter(r['finish']for r in rows))
    print('Means',[(k,statistics.mean(r[k]for r in rows))for k in ('input_tokens','tokens','seconds')])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('d',type=Path)
    ap.add_argument('previous',type=Path)
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--controls',action='store_true')
    opt=ap.parse_args()
    write_report(run(opt.d,opt.previous,opt.preview,opt.controls),opt.d,opt.preview)
