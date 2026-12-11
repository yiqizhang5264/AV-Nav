"""Create a native camera and frontier evidence plate from the blind cohort's failed stalled episode."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def main(archive,reg,out):
    uid='6s7QHgap2fW:5'
    steps=[61,62,63,67]
    entry=next(e for e in json.loads(reg.read_bytes())['entries'] if e['uid']==uid)
    native=next(json.loads(l)['steps'] for l in (archive/'windows.jsonl').read_bytes().splitlines() if json.loads(l)['uid']==uid)
    data={e['policy_step']:e for e in native}
    sites={'A':data[61]['ring']['center'],'B':data[62]['ring']['center']}
    f,axes=plt.subplots(2,4,figsize=(12.8,6.6),gridspec_kw={'height_ratios':[1.,1.1]})
    for j,t in enumerate(steps):
        e=data[t];file=Path(entry['image_dir'])/f'{t}.jpg'
        if hashlib.sha256(file.read_bytes()).hexdigest()!=e['sha']:raise RuntimeError('Changed original frame')
        im=cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
        selected=next(n for n,xy in sites.items() if xy==e['ring']['center'])
        axes[0,j].imshow(im[:1000,:1333])
        axes[0,j].set_title(f't = {t}    |    yaw {e["body"]["yaw"]}°',loc='left',fontsize=12,weight='bold')
        ax=axes[1,j]
        ax.imshow(im[:,2333:3333])
        for n,(x,y) in sites.items():
            ax.add_patch(Circle((x,y),10,edgecolor='#ffffff',facecolor='none',lw=1.2,ls='-' if n==selected else ':'))
            ax.text(x+12,y,n,ha='left',va='center',fontsize=12,color='white',weight='bold',
                    bbox=dict(facecolor='#253747',edgecolor='none',alpha=.82,pad=1))
        ax.set_xlim(421,583);ax.set_ylim(582,420)
        ax.set_title(f'Selected {selected}',loc='left',fontsize=11)
        ax.plot([430,450],[574,574],color='white',lw=2)
        ax.text(440,570,'1 m',color='white',fontsize=8,ha='center',bbox=dict(fc='#253747',ec='none',alpha=.65,pad=.5))
        for a in (axes[0,j],ax):
            a.set_axis_off()
    f.suptitle('Frontier selection at a stationary camera base',x=.035,ha='left',fontsize=19,weight='bold',y=.98)
    f.text(.035,.922,'6s7QHgap2fW:5   |   Original selected station and camera   |   Map-plane separation of A and B: 6.59 m',fontsize=10)
    f.subplots_adjust(left=.035,right=.985,top=.855,bottom=.105,wspace=.08,hspace=.15)
    f.text(.035,.035,'Top: archived camera pane. Bottom: native score-map crop. Solid outline follows the selected station.\n'
           't61 and t63 have byte-identical replayed RGB and depth, matched heading, and the same body position.',fontsize=9)
    f.savefig(out,dpi=170,facecolor='white')
    plt.close(f)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['archive','registration','output']:p.add_argument(n,type=Path)
    a=p.parse_args();main(a.archive,a.registration,a.output)
