"""Audit the deployment optimizer against its exact objective on recorded native decision inputs."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
from cohort_wave import check_row,locked_plan,read_rows
from reference_checks import active_lease
from source_pair import POLICY,ROOT,digest,run_arm,save


def audit(trace,helper):
    module_spec=importlib.util.spec_from_file_location("original_route_dp",helper)
    solver=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(solver)
    functions=solver.source_functions(POLICY/"vlfm/planner/SA_inte.py")
    findings=[]
    for e in read_rows(trace):
        if e["event"]!="route":continue
        obs=e["solver"][0]
        xy=np.array(obs["returned"],dtype=float)
        scores=np.array(obs["returned_values"],dtype=float)
        n=len(xy)-1
        v=dict(t=e["t"],n=n,chosen=e["chosen"],native_first=xy[1].tolist(),
               chosen_is_route_first=bool(np.array_equal(xy[1],e["chosen"])))
        if 2<=n<=10 and np.isfinite(scores).all() and scores.max()>0:
            matrix=functions["build_distance_matrix"](xy,scores,ignore_rot=True)
            exact=solver.evaluate(matrix,functions["build_index_matrix_paths"])
            v["native_order_cost"]=exact["retained_order_cost"]
            v["exact_min"]=exact["exact_min"]
            alternatives=[x["minimum_cost"] for x in exact["best_by_first"]]
            eps=1.e-8+1.e-10*abs(exact["exact_min"])
            v["actual_first_regret"]=max(0.,alternatives[0]-exact["exact_min"])
            v["first_tied_optima"]=[xy[i+1].tolist() for i,value in enumerate(alternatives)
                                    if value<=exact["exact_min"]+eps]
            # Even an exact first station may be changed later by the native retention logic.
            chosen=np.flatnonzero(np.all(xy[1:]==e["chosen"],axis=1))
            v["selected_first_constraint_regret"]=float(min(alternatives[i] for i in chosen)-exact["exact_min"])
            v["solver_first_is_optimal"]=v["actual_first_regret"]<=eps
        findings.append(v)
    return findings


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("root","cohorts","out","helper"):
        parser.add_argument(field,type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/"manager.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    specs=[("historical_discovery",0,72),("fit",0,32)]
    locked_plan(a.out/"plan.json",dict(cohorts=[(a.cohorts/(k+".jsonl")).name for k,_,_ in specs],
                rows=[list(q) for q in specs],queue_sha=[digest(a.cohorts/(k+".jsonl")) for k,_,_ in specs],
                helper_sha=digest(a.helper),solver_input_only=True,
                population="targeted early source-version difference and pre-registered first fit row",
                endpoint="numeric solver and retention decisions on observed prefixes, no efficacy metrics"))
    for cohort,offset,cap in specs:
        dest=a.out/f"{cohort}_{offset}"
        dest.mkdir(exist_ok=True)
        if (dest/"audit.json").exists():continue
        row=read_rows(a.cohorts/(cohort+".jsonl"))[offset]
        split=check_row(row)
        gpu=(a.root/".ch4_policy_gpu3.lock").open("a")
        fcntl.flock(gpu,fcntl.LOCK_EX)
        try:
            q=active_lease(a.root,"qwen04","qwen")
            v=active_lease(a.root,"vision03","vision")
            if not q or not v:raise RuntimeError("Service lease missing; preserve the diagnostic")
            env=json.loads((q/"ready.json").read_text())["env"]
            os.environ.update(env,OPENAI_API_KEY="local",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                              CH4_RENDER_PHYSICAL_GPU="2",CH4_PAIRED_TRACE="1")
            attempt=dest/f"attempt_{time.time_ns()}"
            run_arm(attempt,row["scene"],row["row_index"],split,"route_shadow",cap,3)
        finally:
            gpu.close()
        path=attempt/"ch4_route.jsonl"
        observations=audit(path,a.helper)
        save(dest/"audit.json",dict(uid=row["uid"],cap=cap,route_sha=digest(path),rows=observations))
        print(row["uid"],cap,"observed route inputs",len(observations),flush=True)
