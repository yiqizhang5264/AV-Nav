"""Reproduce the offline tables and the paired RGB viewer from unaltered run outputs."""
import csv,hashlib,json,sys
from pathlib import Path
from collections import Counter
from html import escape


def read(p):
    return json.loads(p.read_bytes())


def csv_out(path,rows):
    names=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names)
        w.writeheader()
        w.writerows(rows)


def main():
    base,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=False)
    audit=base/'audit01'
    src=read(audit/'roster.json')
    assert len(src)==len({r['uid'] for r in src})==92
    direction={2:'左转',3:'右转',4:'抬头',5:'低头'}
    move=lambda acts:'、'.join(direction[x]+'30°' for x in acts)
    items=[]; lookup={}; sweeps=[]
    for f in sorted(audit.glob('*/event.json')):
        v=read(f)
        p=v['online']; path=f.parent.name
        seam=v.get('seam',{})
        linked=bool(seam.get('linked_box'))
        primary=v.get('dominant_seam',{}).get('linked_box')
        history=list(v.get('history',{}).values())
        prev=sum(1 for a in history if a['px'] and not a['touch'])
        cur=v.get('now',{})
        prediction=next((a for a in v['probes'] if a['planned']),{})
        acts=p['actions']
        assert bool(acts)==bool(prediction)
        row=dict(编号=v['i'],Episode=v['uid'],目标=v['target'],观测步=v['t'],
                 首次触边组=int('boundary' in v['group']),原首次触发组=int('original' in v['group']),
                 另组写后空=int('cloud' in v['group']),检测分数=v['score'],检测框=str(v['box']),
                 框边界='|'.join(p['edges']),同侧实心接边=int(p['backed']),掩膜实心段px=str(p['solid']),
                 轴向深度m=round(v['median_depth'],4),调向动作=move(acts),
                 离线主实例类别=v['dominant_category'],离线主实例编号=v['dominant'],
                 离线主实例跨边=primary,离线掩膜目标像素=v['target_hit'],有效掩膜像素=v['n'],
                 离线目标编号=v['best_goal'],同侧目标跨边长度=seam.get('best_run',0),
                 离线目标同侧截断=int(linked),之前12步已有不触边观测数=prev if cur else None,
                 前目标像素=cur.get('px'),后目标像素=prediction.get('px'),
                 前立体角sr=cur.get('sr'),后立体角sr=prediction.get('sr'),
                 后目标可见且不触边=None if not prediction.get('px') else int(not prediction['touch']),
                 宽视野中央一致率=v['native_wide_agreement'],档案=path)
        if acts:
            d=read(base/'redetect01'/path/'detection.json')
            assert d['uid']==v['uid'] and d['step']==v['t'] and d['actions']==acts
            assert d['input_sha']==hashlib.sha256(f.read_bytes()).hexdigest()
            best=d.get('best') or {}
            row.update(调向后同类框数=len(d['found']),掩膜投影覆盖率=best.get('overlap',0),
                       投影关联通过=int(d['associated']),关联后分数=best['score'] if d['associated'] else None)
        sw=base/'sweep01'/path/'event.json'
        if linked and sw.exists():
            extra=read(sw)
            assert len(extra['probes'])==59 and extra['source_rgb']==v['source_rgb']
            assert extra['now']==v['now'] and extra['best_goal']==v['best_goal']
            for shot in [dict(actions=[],**cur),*extra['probes']]:
                sweeps.append(dict(Episode=v['uid'],观测步=v['t'],原地朝向=move(shot['actions']) or '原朝向',
                                   目标像素=shot['px'],立体角sr=shot['sr'],目标仍触边=int(shot['touch']),
                                   可见且不触边=int(shot['px']>0 and not shot['touch'])))
            row['60方向可见且不触边数']=sum(r['可见且不触边'] for r in sweeps[-60:])
        for k in v['group']:
            assert (v['uid'],k) not in lookup
            lookup[v['uid'],k]=row
        items.append(row)
    table=[]
    for rr in sorted(src,key=lambda r:int(r['i'])):
        uid=rr['uid']
        a,b,c=[lookup.get((uid,x),{}) for x in ('original','boundary','cloud')]
        if b:assert 'boundary' in rr['groups'] and b['框边界']
        table.append(dict(Episode=uid,实验编号=rr['i'],目标=a.get('目标'),原首次触发t=a.get('观测步'),
            首次触边t=b.get('观测步'),时间步差=b['观测步']-a['观测步'] if b else None,
            触边组状态=('首次即触边' if a==b else '后续触边') if b else ('后续无合格触边' if a else '原评估无合格框'),
            触边方向=b.get('框边界'),同侧实心接边=b.get('同侧实心接边'),调向=b.get('调向动作'),
            离线核实目标截断=b.get('离线目标同侧截断'),转后可见且不触边=b.get('后目标可见且不触边'),
            关联通过=b.get('投影关联通过'),原分=b.get('检测分数'),关联后分数=b.get('关联后分数'),
            补充写后空t=c.get('观测步'),补充核实目标截断=c.get('离线目标同侧截断'),证据目录=b.get('档案')))
    edge=[r for r in items if r['首次触边组']]
    linked=[r for r in edge if r['离线目标同侧截断']]
    assert len(edge)==77 and len(linked)==22 and len(sweeps)==180
    csv_out(out/'episodes92.csv',table)
    csv_out(out/'all_observations.csv',items)
    csv_out(out/'first_edge77.csv',edge)
    csv_out(out/'verified22.csv',linked)
    csv_out(out/'orientation180.csv',sweeps)
    summary=dict(total=len(table),groups=Counter(r['触边组状态'] for r in table),
                 backed=sum(r['同侧实心接边'] for r in edge),linked=len(linked),
                 backed_linked=sum(r['同侧实心接边'] for r in linked),
                 targets=Counter(r['目标'] for r in linked),pose_ok=sum(bool(r['后目标可见且不触边']) for r in linked),
                 associated=sum(r['投影关联通过'] for r in linked),score80=sum((r['关联后分数'] or 0)>=.8 for r in linked),
                 increased=sum((r['关联后分数'] or 0)>r['检测分数'] for r in linked),
                 sweep_ok=sum(r['可见且不触边'] for r in sweeps))
    print(summary)
    with (out/'summary.json').open('x') as f:json.dump(summary,f,indent=2)
    cards=[]
    for r in sorted(items,key=lambda a:(a['Episode']!='p53SfW6mjZe:42',a['Episode']!='wcojb4TFT35:22',
                                       -a['离线目标同侧截断'],a['Episode'],a['观测步'])):
        if not r['框边界']:continue
        uid=r['Episode'];k=r['档案'];t=r['观测步']
        kind='首个触边框' if r['首次触边组'] else '补充 · 点云写后空'
        truth='目标跨过同侧边界' if r['离线目标同侧截断'] else '未证实目标在该边界截断'
        hit=r['关联后分数']
        conf=f"{hit:.3f}" if hit is not None else '未关联'
        after=r.get('后目标可见且不触边')
        rank='是' if after else ('否' if after==0 else '—')
        margin=r['同侧目标跨边长度']
        info=f"事后核查　主实例 {r['离线主实例类别'] or '未知'} #{r['离线主实例编号']}　·　目标跨边连续 {margin} px　·　调向后目标仍可见且不触边 {rank}"
        imgs=[]
        for frame,title in [('before','原观测'),('after',r['调向动作'])]:
            assert (audit/k/(frame+'.png')).is_file()
            url='../audit01/'+k+'/'+frame+'.png'
            imgs.append(f'<figure><a href="{url}" target="_blank"><img src="{url}" width="640" height="480" loading="lazy" alt="{uid} {title}"></a><figcaption>{title}</figcaption></figure>')
        cards.append(f"""<article data-first="{r['首次触边组']}" data-linked="{r['离线目标同侧截断']}" data-add="{r['另组写后空']}">
        <h2>{uid}　t{t}　{r['目标']} <small>{kind}</small></h2>
        <b>{truth}</b>　·　检测分数 {r['检测分数']:.3f} → {conf}　·　边界 {r['框边界']}
        <section>{''.join(imgs)}</section><p>{escape(info)}</p></article>""")
    assert len(cards)==86
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>第四章 · 截断核查</title><style>
    body{background:#f2f5f6;color:#14334b;font:16px/1.7 'Microsoft YaHei',sans-serif;max-width:1250px;margin:auto;padding:16px 3vw}
    article{background:white;border:1px solid #d6e1e4;border-radius:12px;padding:16px;margin:18px 0}section{display:grid;grid-template-columns:1fr 1fr;gap:12px}figure{margin:12px 0 0}small{font-weight:400;color:#557283}h2{margin:0;font-size:20px}
    nav{position:sticky;top:0;background:#f2f5f6;padding:10px 0}img{width:100%;height:auto;display:block}button,input,select{font:inherit;border:1px solid #a4b5c0;padding:6px;border-radius:6px;max-width:90%}b{color:#087560}p{margin:6px 0}figcaption{text-align:center}a{color:#05725c}
    @media(max-width:760px){section{grid-template-columns:1fr}nav{position:static}}</style>
    <small>HM3Dv1　/　主动复看诊断　/　2026-12-18</small>
    <h1>看到局部后，调向能补全多少？</h1>
    <p>主组 77 集有合格触边框，22 集核实评测目标跨过对应边界。补充 9 帧来自另一触发时机，与主组有重叠。点击图片打开原图。</p>
    <p>相机位置不变。右图只按触边方向调整朝向。原图和调向后的图采用同一检测模型，未关联表示没有找到满足重投影检查的同类掩膜。事后标注只用于核验。目标不触边仍可能存在遮挡。</p>
    <nav><select id="mode"><option value="all">全部并排查看</option><option value="first">首次触边 · 77</option><option value="linked">主组核实目标截断 · 22</option><option value="add">补充触边帧 · 9</option></select>
    <input id="q" placeholder="场景、目标、t 或类别"><span id="count"></span>　<a href="episodes92.csv">逐集表</a></nav>"""+''.join(cards)+"""
    <script>const q=document.getElementById('q'),m=document.getElementById('mode');function redraw(){let n=0;for(const a of document.querySelectorAll('article')){
    const ok=m.value==='all'||(a.dataset[m.value]==='1'&&(m.value!=='linked'||a.dataset.first==='1'));
    a.hidden=!ok||!a.textContent.toLowerCase().includes(q.value.trim().toLowerCase());if(!a.hidden)n++}
    document.getElementById('count').textContent=' 显示 '+n+' 组'}q.oninput=m.onchange=redraw;redraw()</script></html>"""
    with (out/'viewer.html').open('x',encoding='utf8') as f:f.write(html)


if __name__=='__main__':
    main()
