import numpy as np, gzip, json,csv,math,itertools,collections
from pathlib import Path
from collections import Counter,defaultdict
data=[json.loads(l)for l in gzip.open('data.jsonl.gz','rb')]
src=json.loads(Path('inputs.json').read_bytes())
info={i['uid']:i for i in src['rows']}
assert len(data)==len(info)==1805
vote={(x[0][6:],int(x[1])):x[-1].strip() for x in list(csv.reader(open('votes.csv')))[1:]}
def room(x,i):
 v=vote.get((x['uid'].split(':')[0],i),'Unknown room')
 return '?' if 'Tie' in v or 'Unknown' in v else v

# Room types comparable to the published text queries. A general living area and
# a recreational room do not have a one-to-one correspondence to Media Room.
allowed={'tv_monitor':{'Bedroom','Living room','Rec room'},'sofa':{'Bedroom','Living room','Rec room'},
         'bed':{'Bedroom'},'toilet':{'Bathroom','Hall/stairwell','Living room'},
         'plant':{'Living room','Dining room','Bedroom'},'chair':{'Dining room','Living room','Office'}}
def summarize(x,gate=25,seen=5,enough=48,minrun=3):
 n=x['steps'];s=x['success'];q=x['category'];prior=allowed[q];mapping={int(k):v for k,v in x['mapped'].items()}
 tg=set(mapping.values())
 labs=[r if d<=gate else -1 for r,d in zip(x['areas'],x['d_cm'])]
 known={r:room(x,r) for r in set(labs)|tg}
 groups=[];k=0
 for a,u in itertools.groupby(labs):
  b=k+len(list(u))
  if a>=0 and b-k>=minrun:
   if groups and groups[-1][0]==a:
    groups[-1][2]=b
   else:groups.append([a,k,b])
  k=b
 valid=set(x['boxes'])
 clouds=set(x['clouds'])
 nat=set(x['explore'])
 props={};hits=defaultdict(set);strong=defaultdict(set);match=defaultdict(set)
 for i,key,npix,covered in x['vis']:
  if npix>=seen:hits[mapping[key]].add(i)
  if npix>=enough:strong[mapping[key]].add(i)
  if npix>=seen and covered*2>=npix:match[mapping[key]].add(i)
 def union(d): return set().union(*d.values())
 same=[i for i,(a,k,b) in enumerate(groups) if a in tg]
 inside={t for i in same for a,k,b in [groups[i]] for t in range(k,b) if labs[t]==a}
 vus={i for a in tg for i in hits[a] if labs[i]==a and i in inside}
 start=lambda i:groups[i][1] if i<len(groups) else n
 m=union(match);detection=bool(m)
 nz=[i for i,(a,k,b) in enumerate(groups) if known[a] in prior]
 # First visit only. Allow uncertain intervals until the next stable different region.
 p=nz[0] if nz else None
 exited=p is not None and p+1<len(groups)
 def leftcheck(j):
  a,k,b=groups[j]
  return j+1<len(groups) and not any(t<start(j+1) for t in m|clouds|union(strong))
 h=bool(exited and leftcheck(p))
 hv=bool(h and groups[p][0] in tg)
 hnr=bool(hv and not any(i[0]==groups[p][0] for i in groups[p+1:]))
 sa=bool(hv and any(t<start(p+1) for t in hits[groups[p][0]]))
 # Count low affinity only, excluding corridor and ambiguous types, and before
 # any matched instance or accepted native goal. Duplicated poses are a proxy.
 end=min(m|clouds|{n})
 hist=defaultdict(set);revisits=0;repeat=0;days=0;extra=0
 for a,k,b in groups:
  if k>=end:break
  if known[a] in prior or known[a] in ('?','Hall/stairwell'):continue
  cur=[i for i in range(k,min(b,end)) if i in nat and labs[i]==a]
  if not cur:continue
  def cell(i):
   xx,yy,zz=x['loc'][i]
   return (round(xx/50),round(zz/50),x['heads'][i])
  if hist[a]:
   revisits+=1;days+=len(cur)
   repeat+=sum(cell(i) in hist[a] for i in cur)
   if len(cur)>=10 and sum(cell(i) in hist[a] for i in cur)*2>=len(cur):extra+=1
  hist[a].update(cell(i) for i in cur)
 complete=bool(mapping) and len(mapping)==x['n']
 named=complete and all(known[a]!='?' for a in tg)
 outlier=named and not any(known[a] in prior for a in tg)
 near=[key for i,key,pp,cnt in x['vis'] if n-12<=i and pp>=seen and 2*cnt>=pp]
 alt=bool(s and near and all(known[mapping[k]] not in prior|{'?'} for k in near))
 return dict(far_miss=bool(union(hits) and not m and not vus),without_overlap=bool(union(hits) and not m),anyNoBox=bool(union(hits) and not union(hits)&valid),uid=x['uid'],cat=q,hook=x['hook'],ok=s,base=int(x['base']),complete=int(complete),area_covered=sum(r>=0 for r in labs),
             entered=bool(same),had_visible=bool(union(hits)),samevisible=bool(vus),samevisible_nobox=bool(vus and not (vus&valid)),
             nolog_ever=bool(same and not valid),nomatch=bool(same and not detection),nobox=bool(same and not (inside&valid)),
             vis_nohit=bool(vus and not detection),prior=bool(nz),left=exited,early=h,trueearly=hv,neverback=hnr,weakleft=sa,
             repeat=revisits>0,rep_steps=days,old=repeat,low=extra>0,named=named,outlier=outlier,alt=alt,late=bool(near),
             rooms=','.join(sorted(set(known[a] for a in tg))),visits=' '.join(f'{a}/{k}-{b-1}' for a,k,b in groups))
def table(s,title=''):
 names=['entered','nobox','nolog_ever','nomatch','had_visible','samevisible','samevisible_nobox','vis_nohit','prior','left','early','trueearly','weakleft','neverback','repeat','rep_steps','old','low','named','outlier','late','alt']
 print(title,len(s),*(f'{k}={sum(x[k] for x in s)}'for k in names))
ground={x['uid']:x for x in (json.loads(s) for s in gzip.open('ground.jsonl.gz','rb'))}
for xx in data: xx.update(ground[xx['uid']])
ss=[summarize(i) for i in data]
if __name__=='__main__':
 with open('by_episode.csv','w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(ss[0]));w.writeheader();w.writerows(ss)
 for label,flt in [('all',lambda x:True),('complete',lambda x:x['complete']),('tv mapped',lambda x:x['complete']and x['cat']=='tv_monitor'),('regress',lambda x:x['complete'] and x['base'] and not x['ok'])]:
  for s in [0,1]:
   q=[i for i in ss if i['ok']==s and flt(i)]
   if q:table(q,label+str(s))
 print('atypical',Counter((i['cat'],i['rooms'])for i in ss if i['outlier']and i['ok']))
 print('outlier matched late',Counter(i['cat'] for i in ss if i['alt'] and i['outlier']))
 print('late',Counter(i['cat'] for i in ss if i['alt']))
 print('example',next(i for i in ss if i['uid']=='4ok3usBNeis:61'))
 print('area coverage',sum(i['area_covered'] for i in ss)/sum(x['steps']for x in data))
