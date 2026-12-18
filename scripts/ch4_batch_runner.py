"""Serial queue per frozen worker. Keep the recorded prefix and stop at the first complete review."""
import argparse,os,sys,traceback,subprocess,json,gc,time,contextlib
from pathlib import Path
import ch4_adaptive_trip as trip
import ch4_adaptive_dock as dock
import ch4_final_three as review
import ch4_score_frozen as score

def read(p):return json.loads(p.read_bytes())
def invoke(module,*args):
    current,path=sys.argv,sys.path[:]
    try:
        sys.argv=[str(Path(module.__file__).relative_to(Path.cwd())),*map(str,args)]
        module.main()
    finally:
        sys.argv=current
        sys.path[:]=path

def run(b,base,work,i,port,stages):
    code='%03d'%i
    src=base/('scan%d'%(i%2))/code
    if (base/'rescan'/code/'scan.json').is_file():src=base/'rescan'/code
    if read(src/'scan.json')['status']!='trigger':return 'no_trigger'
    prior=next((base/k/code for k in ['advisory','repair','prior'] if (base/k/code/'geometry.json').is_file()),None)
    if prior is None or read(prior/'geometry.json')['status']!='ok':return 'no_prior'
    tr,rv,dk,sc=(work/'trip'/code,work/'review'/(code+'.json'),work/'dock'/code,work/'metrics'/code)
    if 'trip' in stages and not tr.exists():
        invoke(trip,b,src,tr,'--batch','--map','floor','--prior',prior,'--method','filtered','--cycle-guard',
               '--actual-arrival','--contour-audit','--station','ACB','--body-mode','enforce','--exact-ray',
               '--history-init','--joint-threshold-m','0.15')
    if not (tr/'result.json').exists():return 'missing_trip'
    if not (tr/'review_manifest.json').exists():return 'incomplete'
    if 'review' in stages and not rv.exists():
        invoke(review,tr,rv,'--port',port)
    if not rv.exists():return 'pending_review'
    r=read(rv)
    if not r['parse_ok']:return 'review_error'
    if r['verdict']!='positive':return r['verdict']
    if 'dock' in stages and not dk.exists():invoke(dock,b,src,tr,rv,dk)
    if not (dk/'result.json').exists():return 'pending_dock'
    if 'score' in stages and not sc.exists():invoke(score,b,tr,dk,sc)
    if not (sc/'result.json').exists():return 'pending_score'
    result=read(sc/'result.json')
    return ('success' if result['variant']['metrics']['success'] else 'not_recovered') if all(result['checks'].values()) else 'metric_conflict'

def main():
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    a.add_argument('base',type=Path)
    a.add_argument('--work',type=Path)
    a.add_argument('--only',nargs='+',type=int)
    a.add_argument('--n',type=int,default=1);a.add_argument('--shard',type=int,default=0)
    a.add_argument('--port',type=int,required=True)
    a.add_argument('--stages',nargs='+',default=['trip','review','dock','score'])
    a.add_argument('--name',required=True)
    a=a.parse_args()
    work=a.work or a.base
    for sub in ['trip','review','dock','metrics','jobs']:(work/sub).mkdir(exist_ok=True,parents=True)
    dest=work/'jobs'/a.name
    dest.mkdir(exist_ok=False)
    ids=a.only if a.only is not None else range(a.shard,92,a.n)
    (dest/'job.json').write_text(json.dumps(dict(argv=sys.argv,ids=list(ids),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())))
    for i in ids:
        start=time.monotonic()
        with (dest/('%03d.log'%i)).open('x') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            try:
                state=run(a.root,a.base,work,i,a.port,a.stages)
            except (Exception,SystemExit):
                state='error'
                traceback.print_exc()
        gc.collect()
        if 'torch' in sys.modules:sys.modules['torch'].cuda.empty_cache()
        print(i,state,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()
