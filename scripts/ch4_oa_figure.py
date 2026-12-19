"""Static plot of audited planning poses in the episode's own FLU frame."""
from pathlib import Path
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as ml
from matplotlib.patches import Polygon
from scipy.spatial.transform import Rotation


def read(f):
    return json.loads(f.read_bytes())


def cloud_xy(runs):
    # Independent, offline geometry, never supplied to any policy.
    ident = read(runs/'ch4_full_s42_20261218_a/run03/identity.json')
    trip = runs/'ch4_joint_20261218/trip01'
    cloud=[]
    for v in read(trip/'poses.json'):
        with np.load(trip/(v['name']+'.npz')) as a:
            depth=a['depth'].squeeze()
            mask=a['labels'].squeeze()
        j,i=np.where((mask==561)&(depth>.5)&(depth<5.))
        f=320/np.tan(np.radians(39.5))
        p=depth[j,i,None]*np.stack([(i-319.5)/f,(239.5-j)/f,-np.ones(len(i))],axis=1)
        pts=(p@Rotation.from_quat(np.roll(v['rotation'],-1)).as_matrix().T+
             np.asarray(v['position'])-ident['start_position'])@Rotation.from_quat(ident['start_rotation']).as_matrix()
        cloud.append(np.c_[-pts[:,2],-pts[:,0]])
    return np.unique(np.round(np.concatenate(cloud),2),axis=0)


def plot(data, runs, output):
    assert data['all_four_paired']
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':12,'axes.unicode_minus':False})
    ink,nav,hot,teal,grid='#173246','#215eae','#bc4b1e','#08705d','#d9e2e9'
    cloud = cloud_xy(runs)
    ref = np.radians(data['proxy_yaw_deg'])
    R = np.array([[np.cos(ref),-np.sin(ref)],[np.sin(ref),np.cos(ref)]])
    proxy = np.percentile(cloud@R,[1,99],axis=0).mean(0) @ R.T
    lim = [cloud]
    for rec in data['arms'].values():
        lim.append(np.asarray(rec['path_xy'])[:,1:])
        lim.append(np.array([v['xy'] for v in rec['plans'][0]['proposed']['goals']]))
    pts = np.vstack(lim)
    lo,hi = pts.min(0),pts.max(0)
    mid=(lo+hi)*.5
    width=max(hi[0]-lo[0]+1., (hi[1]-lo[1]+1.)*1.23)
    fig,axs=plt.subplots(2,2,figsize=(12,11.7))
    fig.subplots_adjust(left=.066,right=.967,top=.832,bottom=.093,hspace=.315,wspace=.165)
    fig.text(.055,.954,'同一沙发，四种朝向估计下的复看轨迹',size=23,weight='bold',color=ink)
    fig.text(.055,.918,'p53SfW6mjZe · 第 42 集     从 t190 开始显示，四图采用相同比例，横纵坐标单位为米',size=12,color=ink)
    def mark(c,m,s=9,fill=True):
        return ml.Line2D([],[],marker=m,ms=s,mfc=c if fill else 'white',mec=c,lw=0,mew=1.6)
    fig.legend([mark(ink,'^'),ml.Line2D([],[],color=nav,lw=2),mark(hot,'o',9,False),
                mark('#803ca5','D',7),mark(ink,'X'),ml.Line2D([],[],color=teal,lw=3),
                ml.Line2D([],[],color=hot,lw=3)],
               ['起点','实际轨迹','首轮计划点','送审机位','末帧位置','参考正面','首轮估计'],
               loc='center',bbox_to_anchor=(.5,.883),ncols=7,frameon=False,fontsize=11,
               handlelength=1.65,columnspacing=1.35)
    for a,(key,r),name in zip(axs.flat,sorted(data['arms'].items()),
                             ['原几何法','V1 第一峰','V2 第一峰','V1 与点云融合']):
        plan=r['plans'][0]
        angle=np.radians(plan['yaw'])
        n=np.array([np.cos(angle),np.sin(angle)])
        tangent=np.array([-n[1],n[0]])
        c=np.asarray(plan['center'])
        outline=np.array([c+i*plan['size'][0]*tangent/2+j*plan['size'][1]*n/2
                         for i,j in [(-1,-1),(-1,1),(1,1),(1,-1)]])
        a.set_aspect('equal')
        a.set_xlim(mid[0]-width/2,mid[0]+width/2)
        a.set_ylim(mid[1]-width/2.46,mid[1]+width/2.46)
        a.set_axisbelow(True)
        a.grid(True,color=grid,lw=.65)
        a.tick_params(colors='#476179',length=0,labelsize=10,pad=6)
        for s in a.spines.values():s.set_color(grid)
        a.scatter(*cloud.T,s=2,c='#a5b8ca',edgecolors='none',rasterized=True,zorder=2)
        a.add_patch(Polygon(outline,facecolor='none',edgecolor=hot,ls='--',lw=1.35,zorder=3))
        for center,direction,color in [(proxy,R[:,0],teal),(c,n,hot)]:
            a.annotate('',xy=center+direction*.94,xytext=center,
                       arrowprops=dict(arrowstyle='-|>',color=color,lw=2.6,mutation_scale=17),zorder=4)
        path=np.array(r['path_xy'])[:,1:]
        a.plot(*path.T,lw=2.25,color=nav,zorder=3,solid_capstyle='round')
        a.scatter(*path[0],marker='^',c=ink,s=116,zorder=6,edgecolors='white')
        a.scatter(*path[-1],marker='X',c=ink,s=132,zorder=6,edgecolors='white')
        for goal in plan['proposed']['goals']:
            a.scatter(*goal['xy'],facecolors='none',edgecolors=hot,lw=2,s=132,zorder=5)
        for shot in r['shots'].values():
            if shot['reviewed']:
                a.scatter(*shot['xy'],marker='D',c='#803ca5',edgecolors='white',lw=.9,s=63,zorder=5)
        a.set_title(f"{key}   {name}     首轮误差 {plan['yaw_error_proxy_deg']:.1f}°",loc='left',
                    color=ink,fontsize=14,weight='bold',pad=12)
        result='成功' if r['success'] else '失败'
        a.text(.01,-.13,f"{result}    分叉后 {r['post_action_count']} 步 · {r['release_to_terminal_m']:.2f} m    SPL {r['spl']:.3f}",
               transform=a.transAxes,color=ink,fontsize=11)
    fig.text(.055,.016,'蓝灰点为独立点云的水平投影，橙色虚线为首轮估计包围盒。参考方向仅用于事后评价。',fontsize=11,color=ink)
    fig.savefig(output,dpi=185)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('runs',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    plot(read(a.data),a.runs,a.output)
