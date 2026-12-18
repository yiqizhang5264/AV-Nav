"""Alternative size treatment for the same first trigger. Never modify or discard original estimates."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from ch4_batch_prior import fuse,save


def envelope(m,answer):
    # Retain the measured extent as a lower bound on the planning box.
    raw=np.asarray([answer[k+'_m'] for k in ('length','depth','height')],float)
    lo,hi=np.asarray(m['robust_bounds_along_tangent_front_up'])
    bounds=raw.copy()
    bounds[:,2]=np.maximum(bounds[:,2],hi-lo)
    effective=dict(answer)
    for k,v in zip(('length','depth','height'),bounds):
        effective[k+'_m']=v.tolist()
    result=fuse(m,effective)
    result.update(advisory_size=True,raw_intervals=raw,conflict_axes=(hi-lo>raw[:,2]),raw_answer=answer)
    return result

def main():
    root=Path(sys.argv[1])
    sel=[]
    for i in range(92):
        code='%03d'%i
        src=root/'repair'/code
        if not (src/'geometry.json').exists():src=root/'prior'/code
        if not (src/'geometry.json').exists():continue
        load=lambda name:json.loads((src/name).read_bytes())
        p=load('geometry.json')
        if p['status']!='inconsistent_size':continue
        m=load('measurement.json')
        answer=json.loads(load('prior.json')['raw']['choices'][0]['message']['content'])
        assert fuse(m,answer)['status']==p['status']
        result=envelope(m,answer)
        out=root/'advisory'/code
        out.mkdir(parents=True,exist_ok=False)
        result.update({k:p[k] for k in ('uid','target','fork','mask_sha256','depth_file_sha256')})
        result.update(source=str(src),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        save(out/'geometry.json',result)
        save(out/'measurement.json',m)
        sel.append(i)
    print(sel)
if __name__=='__main__':main()
