"""Second check on the estimated room underfoot using actual floor triangles."""
from ch4_region_audit import *
import collections

def ground(path):
 table={int(color,16):int(area) for k,color,name,area in csv.reader(path.with_suffix('.txt').read_text().splitlines()[1:])
        if name.strip().lower() in ('floor','flooring','carpet','rug','bath mat','mat','doormat','shower floor')}
 keys=np.array(sorted(table))
 lookup=np.r_[[table[k] for k in keys],-1]
 tris=[];ids=[]
 for x,c,f in chunks(path):
  j=keys.searchsorted(c);j[np.r_[keys,-1][j]!=c]=len(keys)
  g=lookup[j][f]
  keep=(g[:,0]>=0)&(g[:,0]==g[:,1])&(g[:,0]==g[:,2])
  tris.append(x[f[keep]]);ids.append(g[keep,0])
 tris=np.concatenate(tris)
 mesh=o3.t.geometry.RaycastingScene(nthreads=1)
 mesh.add_triangles(tris.reshape(-1,3),np.arange(tris.size//3,dtype='uint32').reshape(-1,3))
 return mesh,np.concatenate(ids)

def project(data,pos):
 mesh,regions=data
 hit=mesh.compute_closest_points(np.array(pos,dtype='f'),nthreads=1)
 delta=hit['points'].numpy()-pos
 return regions[hit['primitive_ids'].numpy()],np.linalg.norm(delta,axis=1)

def main():
 path,out=map(Path,sys.argv[1:])
 log=jl(path/'data.jsonl')
 with out.open('x') as wr:
  for s in sorted(set(x['uid'].split(':')[0] for x in log)):
   rows=[row for row in log if row['uid'].startswith(s+':')]
   ex=Path(rows[0]['path'])
   file=next((ex/'workspace/data/scene_datasets/hm3d/val').glob('*-'+s+'/*.semantic.glb'))
   data=ground(file)
   shard=Path(read(ex/'identity.json')['shard'])
   assert digest(shard)==rows[0]['shard']
   result={}
   for cat,gg in json.load(gzip.open(shard))['goals_by_category'].items():
    result[cat]=[]
    for g in gg:
     if not g['view_points']:continue
     pv=np.array([v['agent_state']['position'] for v in g['view_points']])
     reg,dist=project(data,pv)
     tally=collections.Counter(map(int,reg[dist<=.25]))
     result[cat].append([g['object_name'],len(pv),tally])
   for row in rows:
    p=Path(row['path'])
    reg,dist=project(data,np.array(row['loc'])/100)
    print(json.dumps(dict(uid=row['uid'],areas=reg.tolist(),d_cm=np.rint(dist*100).astype(int).tolist(),
                          goals=result[s+'.basis.glb_'+row['category']])),file=wr)
   wr.flush()
   print(s,len(rows),flush=True)
if __name__=='__main__':main()
