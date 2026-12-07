"""Plot measured counts, keeping different intervention denominators on separate axes."""
from pathlib import Path
import gzip
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

base=Path(__file__).resolve().parents[1]
g=json.loads((base/"geometry/revocation_summary.json").read_text())["groups"]["all_registered"]
with gzip.open(base/"geometry/run_01_episodes.jsonl.gz","rt") as f:
    rows=[json.loads(line) for line in f]
selected=[r for r in rows if r["group"]=="bad_stop_true_positive"]
short=sum(r['oracle_found'] for r in selected)
extra=json.loads((base/'geometry/extended_terminal.json').read_text())
extra8=sum(len(r['result']['actions_after_prefix'])-1<=8 for r in extra)
fig,ax=plt.subplots(1,2,figsize=(10.7,3.5),gridspec_kw={"width_ratios":[1.05,1.25]},layout="constrained")
left=[sum(bool(r['first_legal_stop']) for r in selected),sum(r["branches"]["blind_forward_stop"]["success"] for r in selected),short,short+extra8,short+len(extra)]
ax[0].barh(range(len(left)),left,color=["#487993","#7f908e","#3c7762","#3c7762","#3c7762"])
ax[0].set_yticks(range(5),["Earlier legal STOP","One forward + STOP","Oracle up to 7 moves","Witnessed by 8 moves","Witnessed by 30 moves"])
for i,v in enumerate(left):ax[0].text(v+.15,i,str(v),va="center")
ax[0].set_xlim(0,13);ax[0].set_xlabel("Recovered original failures");ax[0].invert_yaxis();ax[0].set_title("12 object-distance STOP failures",loc="left",fontsize=12)
keys=['immediate_stop','former_aim_servo','bounded_oracle','bounded_oracle_or_continue'];x=np.arange(4)
win=[g[k]['0']['success'] for k in keys];loss=[32-g[k]['1']['success'] for k in keys]
ax[1].barh(x-.18,win,.32,label='Failure → success',color="#3c7762");ax[1].barh(x+.18,loss,.32,label='Success → failure',color="#aa5b43")
for i in x:
    for v,y in [(win[i],i-.18),(loss[i],i+.18)]:ax[1].text(v+.25,y,str(v),va='center',fontsize=9)
ax[1].set_yticks(x,['STOP now','Track last target + STOP','Local oracle, force STOP','Local oracle or resume'])
ax[1].invert_yaxis();ax[1].set_xlim(0,27);ax[1].set_xlabel("Episode count");ax[1].legend(loc='lower right',fontsize=8)
ax[1].set_title("89 first candidate revocations",loc="left",fontsize=12)
for a in ax:
    a.spines[["right","top"]].set_visible(False);a.set_axisbelow(True);a.xaxis.grid(alpha=.13)
fig.savefig(base/"paired_results.png",dpi=165)
