"""Show measured intermediate, planned-bearing and equal-cost ordinary views in two registered trials."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plate(source,reviews,out):
    results=json.loads(reviews.read_bytes())['rows']
    chosen=[('XB4GS9ShBRE:19',149,3),('ziup5kvtCCR:47',329,1)]
    fig,axes=plt.subplots(2,4,figsize=(14.4,6.9))
    for row,(uid,t,mid) in enumerate(chosen):
        result=next(r for r in results if r['case']['uid']==uid and r['case']['t']==t)
        pair=json.loads((source/(uid.replace(':','_')+'_'+str(t))/'paired.json').read_bytes())
        n=result['cost']
        views=[('Original camera',pair['source'],result['actual']),
               (f'Turn {mid} of {n}',pair['turned'][mid-1],result['align'][mid-1]),
               (f'Map heading after {n} turns',pair['turned'][-1],result['align'][-1]),
               (f'Original route after {n} actions',pair['route'][-1],result['route'][-1])]
        for col,(name,obs,measure) in enumerate(views):
            im=cv2.cvtColor(cv2.imread(obs['rgb_path']),cv2.COLOR_BGR2RGB)
            if hashlib.sha256(im.tobytes()).hexdigest()!=obs['rgb_sha']:raise ValueError('Source image mismatch')
            ax=axes[row,col];ax.imshow(im)
            ax.set_title(name,fontsize=11,fontweight='semibold',loc='left',pad=5)
            ax.set_xticks([]);ax.set_yticks([])
            det=max((d['confidence'] for d in obs['boxes']),default=None)
            label=f"{measure['pixels']:,} legal pixels"
            box='No target box' if det is None else f'Target box {det:.3f}'
            if measure['accepted']:box+=' / Qwen yes'
            ax.set_xlabel(label+'   |   '+box,fontsize=9,loc='left')
            if col==0:ax.set_ylabel(pair['category']+'  |  t'+str(t),fontsize=11,fontweight='bold')
            for spine in ax.spines.values():spine.set_visible(False)
    fig.subplots_adjust(left=.04,right=.987,bottom=.08,top=.87,wspace=.06,hspace=.33)
    fig.suptitle('What the camera actually acquires on the way to a planned frontier bearing',x=.04,ha='left',fontsize=18,fontweight='semibold',y=.979)
    fig.text(.04,.913,'Native Habitat cameras. Offline pixel counts use only the legal HM3D instances. Each ordinary comparator spends the same number of actions.',fontsize=10)
    fig.text(.04,.021,'Chair: XB4GS9ShBRE:19 at t149. Toilet: ziup5kvtCCR:47 at t329. Cases shown are the two turns that expose a legal target among 11 registered intervals.',fontsize=9)
    fig.savefig(out,dpi=150,facecolor='white');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','reviews','out']:p.add_argument(k,type=Path)
    a=p.parse_args();plate(a.source,a.reviews,a.out)