from PIL import Image
from pathlib import Path
import numpy as np,json,math,itertools
rows=json.loads(Path("readout_382.json").read_text())['candidates_in_plot_order']
xy=np.array([x['xy_m_approx'] for x in rows])
g=np.array([x['info_e_s_printed_fit'][0] for x in rows])
angles=np.array([x['gain_yaw_deg'] for x in rows])
points=np.array([2.90489674,-1.67994475])
def readmap(t,thr=45):
 im=np.asarray(Image.open(f'trace/{t}.jpg'),float)
 pal=np.array([im[15+30*i,7551] for i in range(10)])
 px=im[290:620,6533+290:6533+710]
 d=np.linalg.norm(px[:,:,None,:]-pal[None,None],axis=-1)
 v,u=np.where(d.min(-1)<thr)
 return np.c_[(210-v)/20,(210-u)/20],d.argmin(-1)[v,u]
def counts(X,L,p,a,w=79,R=5,r=0.5):
 d=X-p
 h=np.degrees(np.arctan2(d[:,1],d[:,0]))
 cut=((np.abs((h-a+180)%360-180)<=w/2)&(np.linalg.norm(d,axis=1)<=R)&(np.linalg.norm(d,axis=1)>=r))
 return np.bincount(L[cut],minlength=10)

def best(G,extra=10,q=points):
 P=np.array(list(itertools.permutations(range(6))))
 prev=np.column_stack([np.full(len(P),6),P[:,:-1]])
 dp=np.vstack((xy,q))[prev]-xy[P]
 c=((np.linalg.norm(dp,axis=-1)+extra)*(1-G[P]/G.max()/2)*np.arange(6,0,-1)*.95**np.arange(6)).sum(1)
 return {''.join('ABCDEF'[i]for i in P[j]):round(c[j],5) for j in np.argsort(c)[:3]}
def analyze(t=382):
 X,L=readmap(t)
 y=points if t==382 else points+[.125,.2165064]
 G=g.copy().astype(float)
 if t==383:G[2]=64
 C=np.array([counts(X,L,p,a) for p,a in zip(xy,angles)])
 w=np.array([.62,0,0,0,0,0,0,.12,0,0])
 mass=C@w
 ratio=mass/C.sum(1)
 # Diagnostic alternatives, no tuning for performance.
 print(t,G,C.tolist(),mass,ratio)
 print('baseline',best(G,10,y),'zero-rot',best(G,0,y))
 print('mixed examples',[(a,best(G+a*mass/mass.max(),10,y))for a in [0,1,2,5,10]])
 print('ratio',best(G*(1+ratio),10,y))
 if t==382:
  from collections import Counter
  for E in [57,58]:
   Z=G.copy();Z[4]=E
   print('quantization',E,Counter(next(iter(best(Z+np.array(res)*.9999,10,y)))[0] for res in itertools.product((0,1),repeat=6)))
 return dict(t=t,xy=xy.tolist(),heading=angles.tolist(),g=G.tolist(),counts=C.tolist(),weighted=mass.tolist(),stable=ratio.tolist(),base=best(G,10,y),modified=best(G*(1+ratio),10,y),corrected=best(G,0,y))
if __name__=='__main__':
 res=[analyze(t)for t in [382,383]]
 sensitivity=[]
 for thr in [25,45,70]:
  X,L=readmap(382,thr)
  for R in [3.,4.,5.]:
   c=np.array([counts(X,L,p,a,R=R)for p,a in zip(xy,angles)])
   rel=(.62*c[:,0]+.12*c[:,7])/c.sum(1)
   sensitivity.append([thr,R,rel.tolist(),best(g*(1+rel))])
   print('range',thr,R,rel.round(3),next(iter(sensitivity[-1][-1])))
 daily=[]
 for t in range(370,384):
  X,L=readmap(t);daily.append([t,np.bincount(L,minlength=10).tolist()])
 Path('rankings.json').write_text(json.dumps(dict(score=res,range=sensitivity,daily=daily),indent=1))
