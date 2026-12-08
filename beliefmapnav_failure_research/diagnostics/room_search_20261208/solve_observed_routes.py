"""Solve the deployed visit-order objective exactly for an actual frontier decision."""
import argparse
import ast
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np


def source_functions(file):
    text = file.read_bytes()
    if hashlib.sha256(text).hexdigest()!="de3c95763d47e489337032b8de31333ac09a733dfab9c4b00647aa7ce48f53a9":
        raise ValueError("Unexpected frozen planner")
    tree=ast.parse(text)
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and
               node.name in ("abs_angle","build_distance_matrix","build_index_matrix_paths")]
    scope=dict(np=np,cp=np,time=time)
    exec(compile(tree,str(file),"exec"),scope)
    return scope


def evaluate(cost,index_matrix):
    n=len(cost)-1
    if n<2 or n>15:
        raise ValueError("Unexpected or too many frontiers for subset enumeration")
    ordered=tuple(range(1,n+1))
    weights=[(n-j)*.95**j for j in range(n)]
    def fitness(path):
        return sum(weights[j]*cost[a,b] for j,(a,b) in enumerate(zip((0,*path),path)))
    def original_fitness(path):
        idx=index_matrix([[0,*path]],gamma=.95)[0]
        return float(np.sum(idx*cost))
    @lru_cache(None)
    def solve(prev,rest):
        if not rest:
            return 0.,()
        t=n-len(rest)
        vals=[]
        for i,v in enumerate(rest):
            future,seq=solve(v,rest[:i]+rest[i+1:])
            vals.append((weights[t]*cost[prev,v]+future,(v,*seq)))
        return min(vals)
    alternatives=[]
    for i,v in enumerate(ordered):
        future,seq=solve(v,ordered[:i]+ordered[i+1:])
        path=(v,*seq)
        value=float(weights[0]*cost[0,v]+future)
        if not math.isclose(value,original_fitness(path),abs_tol=1e-8):
            raise ValueError("DP disagrees with source weight matrix")
        alternatives.append(dict(first_index0=i,minimum_cost=value,path_index0=[k-1 for k in path]))
    best=min(v["minimum_cost"] for v in alternatives)
    if n<=8:
        brute=min(original_fitness(p) for p in itertools.permutations(ordered))
        if not math.isclose(brute,best,abs_tol=1e-8):
            raise ValueError("Brute-force discrepancy")
    return dict(retained_order_cost=original_fitness(ordered),exact_min=best,
                routes_count=math.factorial(n),brute_checked=n<=8,best_by_first=alternatives)


def main(policy_src, trace, output):
    scope=source_functions(policy_src/"vlfm/planner/SA_inte.py")
    with trace.open() as f:
        c,=[v for line in f if (v:=json.loads(line))["event"]=="candidates"]
    points=np.array([c["robot_xy"],*c["route_xy"]],float)
    gains=np.array([0.,*c["route_scores"]])
    matrix=scope["build_distance_matrix"](points,gains,ignore_rot=True)
    relative=gains/gains.max()
    pure=np.linalg.norm(points[:,None]-points[None,:],axis=-1)*(1.-relative[None,:]/2)
    if not np.allclose(matrix-pure,10*(1.-relative[None,:]/2)):
        raise ValueError("Unexpected constant-angle contribution")
    result=dict(step=c["t"],xy=points.tolist(),route_gain=gains[1:].tolist(),
        nearest_indices_0=c["nearest_idx"],native_index0=c["native_idx"],
        source=str(policy_src/"vlfm/planner/SA_inte.py"),angle_for_equal_zeros=float(scope["abs_angle"](0,0,"rad")),
        deployed=evaluate(matrix,scope["build_index_matrix_paths"]),
        zero_equal_angle=evaluate(pure,scope["build_index_matrix_paths"]))
    with output.open("x") as f:
        json.dump(result,f,indent=2)
    for k in ["deployed","zero_equal_angle"]:
        a=result[k]; j,h=c["nearest_idx"]
        print(k, len(points)-1, a["retained_order_cost"], a["exact_min"],
              a["best_by_first"][j]["minimum_cost"], a["best_by_first"][h]["minimum_cost"],
              min(a["best_by_first"],key=lambda v:v["minimum_cost"])["path_index0"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["policy_src","trace","output"]:
        p.add_argument(k,type=Path)
    args=p.parse_args()
    main(args.policy_src,args.trace,args.output)
