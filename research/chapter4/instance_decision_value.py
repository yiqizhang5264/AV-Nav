"""Empirical observation model for deciding whether another view can change an instance decision."""
from collections import defaultdict
import math

import numpy as np


SIGNALS=("weak","yes","no")
COST=.02


def family(action):
    if action=="stay":return "stay"
    if action in ("right","left"):return "turn"
    if action.startswith("diagonal"):return "diagonal"
    if action.startswith("side"):return "side"
    if action.startswith("retreat"):return "retreat"
    if action.startswith("ahead") or action=="forward":return "approach"
    raise ValueError("Unknown registered camera family: "+action)


def strata(signal, action):
    motion=family(action)
    return ("all","motion/"+motion,signal+"/motion/"+motion,signal+"/camera/"+action)


def support_bin(base, projected):
    if base<=0:return "unmeasured"
    if projected<=0:return "none"
    return "retained" if projected>=.5*base else "reduced"


def fit(rows):
    prevalence=defaultdict(lambda:np.zeros(2))
    availability=defaultdict(lambda:np.zeros(2))
    events=defaultdict(lambda:np.zeros(len(SIGNALS)))
    for row in rows:
        if not row["acquired"]:
            continue
        y,s=row["source_label"],row["source_signal"]
        if y is not None:
            prevalence["all"][y]+=1
            prevalence[s][y]+=1
        # Within each row, multiple cameras in one family jointly carry one vote.
        grouped=defaultdict(list)
        for action,v in row["views"].items():
            if action=="stay":
                continue
            for key in strata(s,action):
                grouped[key].append(v)
            support=support_bin(row["views"]["stay"]["projected_support"],v["projected_support"])
            grouped["visibility/"+family(action)+"/"+support].append(v)
        for key,observed in grouped.items():
            q=np.mean([v["informative"] for v in observed])
            availability[key]+=np.array([1-q,q])
            usable=[v["signal"] for v in observed if v["informative"]]
            if usable and y is not None:
                distribution=np.array([usable.count(k)/len(usable) for k in SIGNALS])
                events["pooled/"+key]+=distribution
                events[str(y)+"/"+key]+=distribution
    serialize=lambda data:{k:v.tolist() for k,v in data.items()}
    return dict(source=serialize(prevalence),availability=serialize(availability),event=serialize(events))


def smooth(table,key,prior,weight):
    counts=np.asarray(table.get(key,np.zeros_like(prior)),dtype=float)
    return (counts+weight*prior)/(counts.sum()+weight)


def source_probability(model,signal):
    p=smooth(model["source"],"all",np.array([.5,.5]),1.)
    return float(smooth(model["source"],signal,p,8.)[1])


def environment(model,source,action,support=None):
    keys=strata(source,action)
    q=np.array([.5,.5])
    # Estimate each class-conditional view response with a shared marginal prior.
    pooled=smooth(model["event"],"pooled/all",np.full(3,1/3),1.5)
    e=[pooled,pooled]
    for key,weight in zip(keys,(2.,8.,12.,16.)):
        q=smooth(model["availability"],key,q,weight)
        e=[smooth(model["event"],str(y)+"/"+key,e[y],weight) for y in (0,1)]
    if support is not None:
        q=smooth(model["availability"],"visibility/"+family(action)+"/"+support,q,16.)
    return float(q[1]),e[0],e[1]


def risk(p):
    return min(p,1-p)


def improvement(prior,availability,negative,positive):
    # Summing joint losses avoids a division for impossible outcomes.
    expected=float(np.minimum(prior*positive,(1-prior)*negative).sum())
    delta=availability*(risk(prior)-expected)
    return float(delta) if delta>1.e-12 else 0.


def decide(model,signal,costs,projections):
    if costs.get("stay")!=0 or "forward" not in costs:
        raise ValueError("Missing no-move or direct-forward reference")
    p=source_probability(model,signal)
    gains={"stay":0.}
    blind={"stay":0.}
    for a in costs:
        if a!="stay":
            support=support_bin(projections["stay"],projections[a])
            gains[a]=improvement(p,*environment(model,signal,a,support))
            blind[a]=improvement(p,*environment(model,signal,a))
    rank=lambda charge:max(gains,key=lambda a:(gains[a]-charge*costs[a],-costs[a],a=="stay",a))
    without=max(blind,key=lambda a:(blind[a]-COST*costs[a],-costs[a],a=="stay",a))
    return dict(prior=p,gains=gains,selected=rank(COST),no_cost=rank(0.),without_projection=without,
                cheap="stay" if signal!="weak" else "forward",costs=costs)


def update(model,source,action,measurement):
    p=source_probability(model,source)
    if action=="stay" or not measurement["informative"]:
        return p
    _,negative,positive=environment(model,source,action)
    i=SIGNALS.index(measurement["signal"])
    joint=p*positive[i]
    return float(joint/(joint+(1-p)*negative[i]))


def scores(p,y):
    return dict(brier=(p-y)**2,log_loss=-math.log(max(1e-12,p if y else 1-p)),
                correct=int((p>=.5)==bool(y)),approach=int(p>=.5))
