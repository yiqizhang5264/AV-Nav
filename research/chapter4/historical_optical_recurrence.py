"""Separate optical re-exposure from detector recurrence after a verified top-candidate cue."""
import argparse
from collections import Counter,defaultdict
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np
import historical_explore_views as h
import historical_longitudinal as survey
import source_views as v


def work(row,episode,entry,gpu):
    windows=defaultdict(set)
    seq=row["actions"]
    anchors=[]
    obs=row.get("observations",{})
    for ts in row["explore"]:
        frame=obs.get(str(ts),{})
        sid=frame.get("top_sid")
        if sid is None:continue
        anchors.append(dict(t=ts,sid=sid,weak=frame["detections"][0]["confidence"]<.8))
        for u in range(ts,min(len(seq),ts+7)):
            if "detections" in obs.get(str(u),{}):windows[u].add(sid)
    if not windows:return dict(uid=row["uid"],registered_sources=0,samples=[],anchors=[])
    engine,ep,groups,cam,tilt,table,target=survey.setup(episode,gpu)
    try:
        seq=h.mode_actions(episode)
        if v.sha(bytes(c for _,c in seq))!=entry["action_bytes_sha256"]:
            raise ValueError("Native action source changed")
        legal={z["semantic_id"] for z in target["goals"] if not z["reasons"]}
        if any(not ss<=legal for ss in windows.values()):raise ValueError("Unresolved target source")
        agent=engine.get_agent(0);v.set_start(agent,ep)
        tracked=set(map(int,obs))
        # Prime renderer, scene caches, and the original actuator history identically to the survey.
        for t,(_,cmd) in enumerate(seq):
            if t in tracked:engine.get_sensor_observations()
            h.actuate(agent,cmd,tilt)
        v.set_start(agent,ep)
        samples=[];mismatches=[]
        for t,(mode,c) in enumerate(seq):
            if t in tracked:raw=engine.get_sensor_observations()
            if t in windows:
                f=obs[str(t)];sem=raw["semantic"]
                digests=(v.sha(v.rgb_only(raw).tobytes()),v.sha(raw["depth"].tobytes()),v.sha(sem.tobytes()))
                bad=[k for k,digest in zip(["rgb_sha","depth_sha","sem_sha"],digests) if digest!=f[k]]
                if bad:mismatches.append(dict(t=t,sensors=bad))
                else:samples.append(dict(t=t,semantic_sha=f["sem_sha"],pixels={s:int(np.count_nonzero(sem==s)) for s in windows[t]}))
            h.actuate(agent,c,tilt)
            if t>=max(windows):break
        return dict(uid=row["uid"],registered_sources=len(anchors),samples=samples,anchors=anchors,mismatches=mismatches)
    finally:
        engine.close()


def summarize(rows):
    counts=defaultdict(Counter);first_seen=set()
    for r in rows:
        lookup={s["t"]:s["pixels"] for s in r["samples"]}
        for s in r["anchors"]:
            k=(r["uid"],s["sid"],s["weak"]);first=k not in first_seen;first_seen.add(k)
            for phase in ["any_source"]+(["first_source_per_instance"] if first else []):
                for horizon in (1,3,6):
                    seen=[lookup.get(t,{}).get(s["sid"]) for t in range(s["t"]+1,s["t"]+1+horizon)]
                    g=counts[f"{'weak' if s['weak'] else 'strong'}_{phase}_h{horizon}"];g["n"]+=1
                    complete=all(x is not None for x in seen);g["complete"]+=complete
                    for minimum in [1,100,1000]:
                        hit=any(i is not None and i>=minimum for i in seen)
                        g[f"observed_ge_{minimum}px"]+=hit;g[f"fully_observed_ge_{minimum}px"]+=hit and complete
    return counts


def main(a):
    import csv
    root=a.run
    if not (root/"complete.json").is_file():raise ValueError("Complete original data needed")
    uids=h.read(root/"protocol.json")["uids"]
    raw={r["episode_uid"]:r for r in csv.DictReader(a.master.open(encoding="utf-8-sig"))}
    refs={r["uid"]:r for r in h.read(a.independent)["entries"]}
    if h.sha(a.independent)!=survey.INDEPENDENT:raise ValueError("Historical independent primary source changed")
    a.out.mkdir()
    v.dump(a.out/"protocol.json",dict(uids=uids,method=h.sha(Path(__file__)),
            rule="Every verified high and low top-source instance, every available bound observation in next 1/3/6 actions, all modes. Binary visible >=1 pixel; 100 and 1000 pixels sensitivity; camera label is privileged offline. Lack of detection alone is never counted as nonvisibility."))
    all_rows=[]
    for uid in uids:
        row=h.read(root/(uid.replace(":","_"))/"trajectory.json")
        while True:
            if a.lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:time.sleep(5);continue
            with a.lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:continue
                item=work(row,raw[uid],refs[uid],a.gpu)
            break
        all_rows.append(item);v.dump(a.out/(uid.replace(":","_")+".json"),item)
    v.dump(a.out/"summary.json",dict(all20=summarize(all_rows),independent19=summarize([r for r in all_rows if r["uid"]!="TEEsavR23oF:0"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("run","master","independent","lock","out"):p.add_argument("--"+s,type=Path,required=True)
    p.add_argument("--gpu",default=2,type=int);a=p.parse_args()
    rt=h.read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,rt["paths"])]
    import cv2,habitat_sim as hs,magnum as mn,requests,probe_semantic_windows as sem,probe_action_geometry as geo,probe_habitat_motion as motion
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,hs,sem,requests,wire
    h.np,h.mn,h.geo,h.motion=np,mn,geo,motion
    cv2.setNumThreads(1);main(a)


