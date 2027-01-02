"""Offline CPU ray casting on recorded HM3Dv1 poses. No policy access."""
import os,sys,hashlib,gzip,json,argparse,time,subprocess as sp
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")

import numpy as np,csv
def chunks(scene):
 with open(scene,'rb') as f:
  h=f.read(20);m=json.loads(f.read(int.from_bytes(h[12:16],'little')));f.read(8);b=f.read()
 assert not any(set(n)&{'translation','matrix','rotation','scale'} for n in m['nodes'])
 def arr(j):
  a=m['accessors'][j]; v=m['bufferViews'][a['bufferView']]
  typ={5126:'f',5123:'H',5121:'B',5125:'I'}[a['componentType']]
  return np.frombuffer(b,typ,a['count']*{'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']],offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(a['count'],-1)
 for mesh in m['meshes']:
  for p in mesh['primitives']:
   at=p['attributes'];x=arr(at['POSITION']);c=arr(at['COLOR_0']);c=c[:,:3].astype('f')/np.iinfo(c.dtype).max
   c=(np.where(c<=0.0031308,c*12.92,1.055*c**(1/2.4)-.055)*255).round().astype('i')
   x=x[:,[0,2,1]].copy();x[:,2]*=-1
   yield x, c@np.array([65536,256,1]),arr(p['indices']).reshape(-1,3)

import open3d as o3
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import cKDTree

def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f): return json.loads(f.read_bytes())
def jl(f): return [json.loads(z) for z in f.read_bytes().splitlines() if z.endswith(b'}')]
def world(ident,gps):
 return Rot.from_quat(ident['start_rotation']).apply(gps)+ident['start_position']

def basis(ident,yaw,pitch):
 aa=Rot.from_quat(ident['start_rotation']).as_matrix()
 h=Rot.from_euler('y',yaw,degrees=True).as_matrix()
 v=Rot.from_euler('x',pitch,degrees=True).as_matrix()
 return (aa@h@v@np.diag([1,-1,-1])).astype('f')

def meshdata(path):
 lines=path.with_suffix('.txt').read_text().splitlines()
 table={int(color,16):(int(k),name.strip().lower(),int(area)) for k,color,name,area in csv.reader(lines[1:]) if k.strip()}
 keys=np.array(sorted(table))
 lookup=np.r_[[table[k][0] for k in keys],-1]
 meta={k:(name,reg) for k,name,reg in table.values()}
 xyz,faces,ids=[],[],[]
 n=0
 for x,c,idx in chunks(path):
  j=keys.searchsorted(c)
  j[np.r_[keys,-1][j]!=c]=len(keys)
  xyz.append(x);ids.append(lookup[j]);faces.append(idx.astype('i')+n);n+=len(x)
 points=np.vstack(xyz)
 ids=np.concatenate(ids)
 tri=np.vstack(faces)
 colour=ids[tri]
 fi=np.where((colour[:,0]==colour[:,1]) & (colour[:,0]==colour[:,2]),colour[:,0],-1)
 low=np.full((max(meta)+2,3),np.inf);high=-low.copy()
 np.minimum.at(low,ids,points);np.maximum.at(high,ids,points)
 boxes={k:np.stack([low[k],high[k]]) for k in meta if np.isfinite(low[k,0])}
 regions=np.full(max(meta)+2,-1)
 for k,(name,reg) in meta.items():
  if name in ('floor','flooring'): regions[k]=reg
 ground=regions[ids]
 tree=cKDTree(points[ground>=0])
 mesh=o3.t.geometry.RaycastingScene(nthreads=1)
 mesh.add_triangles(points,tri.astype('uint32'))
 return mesh,fi,tree,ground[ground>=0],boxes,meta

def mapper(goals,boxes,meta):
 match={}
 for g in goals:
  name=g['object_name'].rsplit('_',1)[0].strip().lower()
  hit=[k for k in boxes if meta[k][0]==name and np.linalg.norm(np.mean(boxes[k],0)-g['position'])<.01]
  if len(hit)==1:match[int(hit[0])]=int(meta[hit[0]][1])
 return match

def visible(mesh,fi,boxes,targets,cameras,bases,step):
 # Ray cast only within projections. All scene surfaces still occlude the target.
 focal=320/np.tan(np.deg2rad(39.5))
 u,v=np.meshgrid(np.arange(step/2,640,step),np.arange(step/2,480,step))
 dirs=np.array([(u.ravel()-320)/focal,(v.ravel()-240)/focal,np.ones(u.size)],'f').T
 corners=np.indices((2,2,2)).reshape(3,8).T
 result=[[] for p in cameras]
 centers=cameras.copy().astype('f');centers[:,1]+=.88
 for k in targets:
  c=boxes[k][corners,np.arange(3)]
  rel=(c[None]-centers[:,None,:]) @ bases
  z=rel[:,:,2]
  uv=rel[:,:,:2]*focal/z.clip(.01)[:,:,None]+[320,240]
  a=np.floor(uv.min(1)/step).astype(int).clip(min=0)
  b=np.minimum(np.ceil(uv.max(1)/step).astype(int),u.shape[::-1])
  idx=np.where((z.max(1)>.01)&(a<b).all(1))[0]
  for start in range(0,len(idx),80):
   rows=idx[start:start+80]
   lens=(b[rows]-a[rows]).prod(1)
   which=np.repeat(rows,lens)
   flat=np.arange(len(which))-np.repeat(np.cumsum(lens)-lens,lens)
   width=b[which,0]-a[which,0]
   index=(a[which,1]+flat//width)*u.shape[1]+a[which,0]+flat%width
   ray=np.empty((len(which),6),'f');ray[:,:3]=centers[which]
   ray[:,3:]=np.einsum('nij,nj->ni',bases[which],dirs[index])
   pid=mesh.cast_rays(ray,nthreads=1)['primitive_ids'].numpy()
   hit=np.flatnonzero((pid<len(fi)) & (fi[np.minimum(pid,len(fi)-1)]==k))
   tt,first,count=np.unique(which[hit],return_index=True,return_counts=True)
   for i,j,n in zip(tt,first,count):
    pix=index[hit[j:j+n]]
    result[i].append((k,u.ravel()[pix],v.ravel()[pix]))
 return result

def run(row,data,goals,step):
 p=Path(row['path'])
 identity=read(p/'identity.json')
 assert identity['scene']+':'+str(identity['row_index'])==row['uid']
 assert identity['category']==row['category']
 pre=jl(p/'prefix.jsonl')
 obs=[e for e in jl(p/'active/events.jsonl') if e['event']=='obs']
 assert [x['t'] for x in obs]==[x['t'] for x in pre]==list(range(row['steps']))
 assert pre[-1]['action']==0 or len(pre)==500
 gps=np.array([s['gps'] for s in pre])
 pos=world(identity,gps)
 assert np.max(abs(gps[:,[2,0]]+np.array([x['xy'] for x in obs])))<.001
 mesh,fi,tree,reg,boxes,meta=data
 dist,index=tree.query(pos)
 regions=reg[index]
 goal=[g for g in goals if g['view_points']]
 t=mapper(goal,boxes,meta)
 legal=np.array([v['agent_state']['position'] for g in goal for v in g['view_points']])
 vdist=cKDTree(legal).query(pos)[0]
 bases=basis(identity,[x['yaw'] for x in obs],[x['pitch'] for x in obs])
 hits=visible(mesh,fi,boxes,t,pos,bases,step)
 vis=[]
 for i,targets in enumerate(hits):
  for k,u,v in targets:
   count=0
   for (x,y,X,Y),conf in obs[i]['boxes']:
    count=max(count,int(((u>=x)&(u<=X)&(v>=y)&(v<=Y)).sum()))
   vis.append([int(i),k,len(u),count])
 headings=[int(round(x['yaw']/30))%12 for x in obs]
 return dict(uid=row['uid'],success=row['success'],base=row.get('source_tag')=='did_not_fail',
             category=row['category'],hook=row.get('hook'),path=str(p),steps=len(obs),stop=row.get('stop_source'),
             shard=identity['shard_sha256'],prefix=digest(p/'prefix.jsonl'),events=digest(p/'active/events.jsonl'),
             n=len(goal),mapped=t,areas=regions.tolist(),d_cm=np.rint(100*dist).astype(int).tolist(),
             heads=headings,vis=vis,near=int(vdist.argmin()),mindist=float(vdist.min()),terminal=float(vdist[-1]),
             clouds=[i for i,x in enumerate(obs) if x['native_cloud']],
             boxes=[i for i,x in enumerate(obs) if len(x['boxes'])],
             loc=np.round(pos*100).astype(int).tolist(),
             explore=[i for i,x in enumerate(obs) if x['phase']=='native' and not x['native_cloud']])

def main():
 par=argparse.ArgumentParser()
 par.add_argument('root',type=Path)
 par.add_argument('out',type=Path)
 par.add_argument('--step',type=int,default=8)
 par.add_argument('--n',type=int,default=1805)
 par.add_argument('--pilot',action='store_true')
 a=par.parse_args()
 main=a.root/'ch4_hm3dv1_name_20261228a'
 rows=(read(main/'carryover.json')+jl(main/'results.jsonl'))[:a.n]
 assert len(set(r['uid'] for r in rows))==a.n
 a.out.mkdir(exist_ok=False)
 B=a.root/'ch4_opportunity34_20270102d/episodes/0378/B/attempt_01/run'
 (a.out/'inputs.json').write_text(json.dumps(dict(args=sys.argv,commit=sp.check_output(['git','rev-parse','HEAD'],text=True).strip(),o3=o3.__version__,rows=rows)))
 src=B/'workspace/data/scene_datasets/hm3d/val'
 key='4ok3usBNeis:61'
 with (a.out/'data.jsonl').open('x') as f:
  for s in sorted(set(x['uid'].split(':')[0] for x in rows),key=lambda s:s!='4ok3usBNeis'):
   tic=time.time()
   path=next(src.glob('*-'+s+'/'+s+'.semantic.glb'))
   data=meshdata(path)
   sample=next(x for x in rows if x['uid'].startswith(s+':'))
   shard=Path(read(Path(sample['path'])/'identity.json')['shard'])
   goals=json.load(gzip.open(shard))['goals_by_category']
   sha=digest(shard)
   if s==key.split(':')[0]:
    x=next(z for z in rows if z['uid']==key)
    y=run(dict(x,path=str(B)),data,goals[s+'.basis.glb_tv_monitor'],a.step)
    (a.out/'case.json').write_text(json.dumps(y))
    print(y['vis'][:25],y['mapped'],y['terminal'],y['areas'][382],y['d_cm'][382],flush=True)
    if a.pilot:break
   n=0
   for row in rows:
    if not row['uid'].startswith(s+':'):continue
    try:
     y=run(row,data,goals[s+'.basis.glb_'+row['category']],a.step)
     assert y['shard']==sha
    except Exception as e:
     y=dict(uid=row['uid'],error=repr(e))
     print(y,flush=True)
    print(json.dumps(y,separators=(',',':')),file=f)
    n+=1
   f.flush()
   print(s,n,round(time.time()-tic,2),digest(path),flush=True)
   del data
if __name__=='__main__': main()
