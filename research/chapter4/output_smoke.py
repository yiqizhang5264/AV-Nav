"""Run the existing frozen source_pair worker with only its final output hook changed.

Set the same service environment used by the original source_pair runner. The
controller acquires the existing shared GPU lock with a nonblocking attempt.
"""
import argparse
import atexit
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def save(path, data):
    with path.open("x",encoding="utf8") as f:json.dump(data,f,indent=2,allow_nan=False)


def hash_array(x):
    import numpy as np
    if hasattr(x,"detach"):x=x.detach().cpu().numpy()
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def first_worker(native_path, dst, arm, cap, mode):
    runner=load(native_path,"frozen_pair_benchmark")
    output=load(Path(__file__).with_name("diagnostic_output.py"),"frozen_diag_output")
    original_run=runner.runpy.run_module
    def start(name,*args,**kwargs):
        if name!="vlfm.run":return original_run(name,*args,**kwargs)
        restore=output.install("compact" if mode=="compact_passive" else mode)
        if mode=="compact_passive":
            sidecar=load(Path(__file__).with_name("passive_native_evidence.py"),"frozen_passive_native_evidence")
            atexit.register(sidecar.install(dst))
        from vlfm.policy.itm_policy import BaseITMPolicy
        old=BaseITMPolicy._get_policy_info
        from vlfm.vlm.openai_api import OpenAI_API
        records=[];reviews=[];same_frame=[]
        full_identity=os.environ.get("CH4_DIAGNOSE_OUTPUT_IDENTITY")=="1"
        if full_identity:
            identities=load(Path(__file__).with_name("readout_identity.py"),"native_readout_identity")
            measurements=load(Path(__file__).with_name("readout_measures.py"),"native_readout_measures")
        def bind_review(method,original):
            def traced(client,image,category,*extra,**kwargs):
                ticket=dict(step=len(records),method=method,contour_rgb_sha256=hash_array(image),
                            target=str(category),extra=list(extra),model=client.model,
                            generation=client.request_kwargs)
                result=original(client,image,category,*extra,**kwargs)
                reviews.append(dict(ticket,result=result))
                return result
            return traced
        for name_ in ("detection_refinement","detection_choise"):
            setattr(OpenAI_API,name_,bind_review(name_,getattr(OpenAI_API,name_)))
        def timed(self,det):
            nested=time.perf_counter()
            check=None
            if full_identity and mode=="native":
                info,check=identities.capture(old,self,det,output.compact_info)
            else:
                info=old(self,det)
            if full_identity:
                same_frame.append(dict(frame=self.step_num,within_frame=check,**measurements.measure(self)))
            elapsed=time.perf_counter()-nested
            positions=self.slam._camera_positions
            obs=self._observations_cache
            rgb,depth=obs["object_map_rgbd"][0][:2]
            rec=dict(frame=self.step_num,mode=self.mode,info_keys=sorted(info),elapsed_s=elapsed,
                     target_detected=bool(info["target_detected"]),stop_called=bool(info["stop_called"]),
                     target_cloud=hash_array(info["target_point_cloud"]),goal=hash_array(info["nav_goal"]),
                     trajectory_num=self._traj_vis._num_drawn_points,nposes=len(positions),
                     room_coords=hash_array(self.room_coords.detach().cpu().numpy()) if self.room_coords is not None else None,
                     room_classes=hash_array(self.room_categories.detach().cpu().numpy()) if self.room_categories is not None else None,
                     path_cache=hash_array(self._traj_vis._cached_path_mask) if self._traj_vis._cached_path_mask is not None else None)
            rec.update(rgb=hash_array(rgb),depth=hash_array(depth),gps=hash_array(obs["robot_xy"]),
                       heading=hash_array(obs["robot_heading"]),frontier_set_order=hash_array(obs["frontier_sensor"]),
                       frontier_gains=[[hash_array(k),[hash_array(x) for x in v[:4]]] for k,v in self.gain_dict.items()],
                       target=info["target_object"],annotated_rgb=hash_array(info.get("annotated_rgb",[])),
                       annotated_depth=hash_array(info.get("annotated_depth",[])),obstacle_map=hash_array(info.get("obstacle_map",[])))
            import random
            import numpy as np
            import torch
            rec["rng_python"]=hashlib.sha256(repr(random.getstate()).encode()).hexdigest()
            rec["rng_numpy"]=hashlib.sha256(repr(np.random.get_state()[2:]).encode()+np.random.get_state()[1].tobytes()).hexdigest()
            rec["rng_torch_cpu"]=hash_array(torch.get_rng_state().numpy())
            rec["rng_torch_cuda"]=hash_array(torch.cuda.get_rng_state().cpu().numpy()) if torch.cuda.is_initialized() else None
            records.append(rec)
            return info
        BaseITMPolicy._get_policy_info=timed
        @atexit.register
        def done():
            if full_identity:save(dst/"exact_room_gain_trace.json",dict(mode=mode,frames=same_frame))
            BaseITMPolicy._get_policy_info=old
            save(dst/"output_trace.json",dict(mode=mode,suppressed=restore(),records=records,reviews=reviews))
        return original_run(name,*args,**kwargs)
    runner.runpy.run_module=start
    runner.worker(dst,arm,cap)


def controller(a):
    native=a.runner.resolve()
    runner=load(native,"frozen_pair_controller")
    out=a.out.resolve()
    orig_run=runner.subprocess.run
    current=[None]
    def launch(cmd,*args,**kwargs):
        if isinstance(cmd,list) and len(cmd)>5 and cmd[2]==str(native) and cmd[3]=="worker":
            actual=[*cmd[:2],str(Path(__file__).resolve()),"worker",str(native),*cmd[4:],current[0]]
            save(Path(cmd[4])/"output_probe_launch.json",dict(frozen_original=cmd,actual=actual,
                 native_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                 adapter_sha256=hashlib.sha256(Path(__file__).with_name("diagnostic_output.py").read_bytes()).hexdigest()))
            return orig_run(actual,*args,**kwargs)
        return orig_run(cmd,*args,**kwargs)
    runner.subprocess.run=launch
    # Opening r+ requires the lock to already exist; a misspelled lock path
    # cannot accidentally create a second lock for the same GPU.
    with a.lock.open("r+") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX if a.wait_for_lock else fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit("GPU lock already in use; no run started")
        out.mkdir(parents=True,exist_ok=False)
        if a.services:
            from service_generation import resolve_service
            identities={}
            env={}
            for expected in a.services:
                folder=resolve_service(expected)
                plan=folder/"plan.json";ready=folder/"ready.json"
                p=json.loads(plan.read_bytes())
                for service,rec in p["ports"].items():
                    pid=int(rec["pid"]);os.kill(pid,0)
                    if not Path(f"/proc/{pid}/cmdline").exists():raise RuntimeError("Expired "+service)
                    with socket.create_connection(("127.0.0.1",int(rec["port"])),timeout=5):pass
                    identities[service]=dict(pid=pid,port=rec["port"],plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
                                             lease=str(folder),expected_lease=str(expected),
                                             current_cmdline_sha256=hashlib.sha256(Path(f"/proc/{pid}/cmdline").read_bytes()).hexdigest())
                env.update(json.loads(ready.read_bytes())["env"])
            os.environ.update(env)
            entry=json.load(urllib.request.urlopen(env["OPENAI_BASE_URL"]+"/models",timeout=10))["data"]
            if not any(x["id"]==env["BELIEFMAPNAV_LLM_MODEL"] and "c202236235762e1c871ad0ccb60c8ee5ba337b9a" in x["root"] for x in entry):
                raise RuntimeError("Wrong Qwen service revision")
            save(out/"service_generation.json",identities)
        for mode in a.modes:
            current[0]=mode
            runner.run_arm(out/mode,a.scene,a.index,"train","baseline",a.cap,a.gpu)
        summary={}
        for mode in a.modes:
            d=out/mode
            m=json.loads((d/"outcome.json").read_bytes())
            t=json.loads((d/"output_trace.json").read_bytes())
            summary[mode]=dict(action_sha256=m["action_sha256"],action_mode_sha256=m["action_mode_sha256"],
                               metrics=m["metrics"],steps=m["steps"],elapsed_s=m["elapsed_s"],
                               suppressed=t["suppressed"],collages=len(list((d/"merge_images").glob("*/*.jpg"))),
                               diagnostic_s=sum(x["elapsed_s"] for x in t["records"]),
                               reviews=t["reviews"],
                               state_hash=hashlib.sha256(json.dumps([{k:v for k,v in x.items() if k!="elapsed_s"}
                                                                     for x in t["records"]],sort_keys=True).encode()).hexdigest())
        save(out/"comparison.json",summary)


if __name__=="__main__":
    if sys.argv[1]=="worker":
        first_worker(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],int(sys.argv[5]),sys.argv[6])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("runner",type=Path);p.add_argument("out",type=Path);p.add_argument("lock",type=Path)
        p.add_argument("scene");p.add_argument("index",type=int)
        p.add_argument("--modes",nargs="+",choices=["native","sink","compact","compact_passive"],default=["native","compact"])
        p.add_argument("--cap",type=int,default=32);p.add_argument("--gpu",type=int,default=3)
        p.add_argument("--wait-for-lock",action="store_true")
        p.add_argument("--services",type=Path,nargs="+")
        controller(p.parse_args())
