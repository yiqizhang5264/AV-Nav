from room_stats import *
def calc():
 results=[]
 for gate in [15,25,40]:
  for thr in [1,5,20] if gate==25 else [5]:
   for ok in (0,1):
    q=[summarize(x,gate=gate,seen=thr) for x in data if x['success']==ok and x['n']==len(x['mapped'])]
    results.append(dict(gate=gate,min_ray=thr,ok=ok,n=len(q),**{k:sum(i[k]for i in q)for k in ('entered','samevisible','vis_nohit','without_overlap','had_visible','left','early','trueearly','neverback','repeat','low')}))
 with open('sensitivity.csv','w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
 for n in (100,200,300):
  for ok in (0,1):
   xs=[]
   for x in data:
    if x['success']!=ok or x['steps']<n:continue
    clipped=dict(x,steps=n,**{k:x[k][:n]for k in ['loc','areas','d_cm','heads']},vis=[i for i in x['vis']if i[0]<n],**{k:[i for i in x[k]if i<n]for k in ['clouds','boxes','explore']})
    xs.append(summarize(clipped))
   print(n,ok,len(xs),sum(i['low']for i in xs),sum(i['repeat']for i in xs))
 pp=[]
 for x,u in zip(data,ss):
  if u['complete'] and u['without_overlap'] and not u['ok'] and not u['entered']:
   m=max(v[2]for v in x['vis'])
   pp.append(dict(uid=u['uid'],scene=u['uid'].split(':')[0],base=u['base'],category=u['cat'],max_rays=m,small=int(m<48),first=min(v[0]for v in x['vis']if v[2]>=5),last=max(v[0]for v in x['vis']if v[2]>=5)))
 with open('outside.csv','w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=pp[0]);w.writeheader();w.writerows(pp)
 print(len(pp),sum(i['small']for i in pp))
if __name__=='__main__':calc()
