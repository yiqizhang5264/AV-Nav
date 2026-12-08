"""Check the historical Habitat split in a fresh workspace, then optionally run one frozen sentinel."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from build_episode_index import checksum, jdump


CONDA = Path("/home/zyq/miniconda3/envs/vlfm/bin/python")
SENTINELS = {"bxsVRursffK:83", "bxsVRursffK:56"}
HANDOFF_CASES = {"bxsVRursffK:81", "bxsVRursffK:52"}
ROOM_CASES = {"p53SfW6mjZe:91", "p53SfW6mjZe:50"}
PORTS = {"GROUNDING_DINO_PORT":"14181", "BLIP2ITM_PORT":"14182", "SAM_PORT":"14183", "YOLOV7_PORT":"14184"}
OBSERVER_ENTRY = """import importlib.util, runpy, sys
from pathlib import Path
observer_path, uid, output = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("bmn_diagnostic_observer", observer_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
recorder = module.install(Path(output), uid)
sys.argv = ["vlfm.run", *sys.argv[4:]]
try:
    runpy.run_module("vlfm.run", run_name="__main__", alter_sys=True)
finally:
    recorder.stream.close()
"""

PAIRED_ENTRY = """import runpy, sys
from pathlib import Path
script_dir, uid, dest, arm = sys.argv[1:5]
sys.path.insert(0, script_dir)
from closed_loop_gate import install
out = Path(dest)
recorder = install(out/"observer.jsonl", uid, out/"gate.jsonl", out/"prefix.jsonl", arm)
from closed_loop_vqa import install as couple_vqa
couple_vqa(out, arm, uid, recorder)
sys.argv = ["vlfm.run", *sys.argv[5:]]
try:
    runpy.run_module("vlfm.run", run_name="__main__", alter_sys=True)
except BaseException:
    recorder.close(completed=False)
    raise
else:
    recorder.close(completed=True)
"""


def write_json(path, data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")


def indexed(root, uid, cohort="first_wave"):
    allowed = {"first_wave": SENTINELS, "matched_handoff": HANDOFF_CASES, "room_forks": ROOM_CASES}[cohort]
    with (root/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["episode_uid"]==uid]
    if len(rows)!=1 or uid not in allowed:
        raise ValueError("Requested identity is outside the specified research cohort")
    return rows[0]


def historical_runtime(executable):
    code = """import importlib.util as u,json,sys
names=('habitat','habitat_baselines','habitat_sim','numpy','torch','open3d','frontier_exploration','cupy')
print(json.dumps({'origins':{k:u.find_spec(k).origin for k in names},'paths':sys.path}))"""
    return json.loads(subprocess.check_output([str(executable),"-c",code],text=True))


class CaptureDataset:
    def __init__(self, config, dataset):
        self.dataset=dataset

    def seed(self, seed):
        self.seed_value=seed


def probe(row,dest):
    import importlib.util
    from habitat.datasets import make_dataset
    from habitat.utils.env_utils import make_env_fn
    from omegaconf import OmegaConf
    from runtime_summary import extract_config
    from probe_action_geometry import load_dataset
    historical = json.loads((dest/"historical_runtime.json").read_text())
    policy_root=Path(os.environ["BMN_AA_POLICY_ROOT"]).resolve()
    package_origin=Path(importlib.util.find_spec("vlfm").origin).resolve()
    if package_origin!=policy_root/"vlfm/__init__.py" or Path("config").resolve()!=policy_root/"config":
        raise ValueError("Active policy or Hydra config escaped the requested source snapshot")
    actual = {k:importlib.util.find_spec(k).origin for k in historical["origins"]}
    if actual!=historical["origins"]:
        raise RuntimeError(f"Import origins differ from historical interpreter: {actual}")
    flat,source_cfg=extract_config(Path(row["provenance_path"]).with_name("stderr.log"))
    seed=flat["habitat.seed"]
    if seed!=100 or flat["habitat_baselines.num_environments"]!=1 or flat["habitat.environment.iterator_options.shuffle"]:
        raise ValueError("Unrecognized historical seed or environment configuration")
    dataset_config={k[len("habitat.dataset."):]:v for k,v in flat.items() if k.startswith("habitat.dataset.")}
    dataset_config["split"]=flat["habitat_baselines.eval.split"]
    dc=OmegaConf.create(dataset_config)
    all_scenes=make_dataset(dc.type).get_scenes_to_load(dc)
    random.Random(seed).shuffle(all_scenes)
    dc.content_scenes=all_scenes
    cfg=OmegaConf.create({"dataset":dc,"seed":seed})
    selected=make_env_fn(cfg,CaptureDataset)
    episodes=selected.dataset.episodes
    if len(episodes)!=1 or selected.seed_value!=seed:
        raise ValueError("Historical factory did not produce exactly one episode")
    ep=episodes[0]
    raw, ds_sha = load_dataset(Path(row["dataset_file"]))
    archived=raw["episodes"][int(row["episode_id"])]
    raw_goals=raw["goals_by_category"][ep.goals_key]
    raw_tuple=[(str(v["object_id"]),[p["agent_state"]["position"] for p in v["view_points"]]) for v in raw_goals]
    live_tuple=[(str(v.object_id),[list(p.agent_state.position) for p in v.view_points]) for v in ep.goals]
    uid=Path(ep.scene_id).name.split(".")[0]+":"+str(ep.episode_id)
    if (uid!=row["episode_uid"] or ep.object_category!=row["target_category"] or
            list(ep.start_position)!=archived["start_position"] or list(ep.start_rotation)!=archived["start_rotation"] or
            hashlib.sha256(jdump(archived).encode()).hexdigest()!=row["dataset_row_sha256"] or live_tuple!=raw_tuple):
        raise ValueError(f"Original Habitat dataset yielded a different identity, initial pose or goal set: {uid}")
    write_json(dest/"selected.json",dict(uid=uid,episode_id=ep.episode_id,scene_id=ep.scene_id,category=ep.object_category,
           shuffled_scenes=all_scenes,global_index=int(row["global_index"]),goals_key=ep.goals_key,seed=seed,
           goal_instances=len(ep.goals),legal_viewpoints=sum(len(v[1]) for v in live_tuple),
           legal_views_by_instance_sha256=hashlib.sha256(jdump(raw_tuple).encode()).hexdigest(),
           start_position=ep.start_position,start_rotation=ep.start_rotation,dataset_sha256=ds_sha,
           episode_sha256=row["dataset_row_sha256"],config_block_sha256=source_cfg["extracted_block_sha256"],
           factory_file=make_env_fn.__code__.co_filename,package_origins=actual,
           active_policy_package=str(package_origin),active_config=str(Path("config").resolve())))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("uid",choices=sorted(SENTINELS | HANDOFF_CASES | ROOM_CASES))
    p.add_argument("--cohort",choices=["first_wave","matched_handoff","room_forks"],default="first_wave")
    p.add_argument("out",type=Path)
    p.add_argument("--arm",choices=["A0","A1","L","control","treatment"],default="A0")
    p.add_argument("--gpu",type=int,default=3)
    p.add_argument("--policy-root",type=Path,help="Isolated deployment snapshot, optionally instrumented for L")
    p.add_argument("--run",action="store_true",help="Start the original closed-loop evaluator after CPU identity verification")
    p.add_argument("--probe",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    root,out=args.root.resolve(),args.out.resolve()
    row=indexed(root,args.uid,args.cohort)
    if args.probe:
        probe(row,out)
        return
    source=Path(row["source_root"])
    policy=(args.policy_root or source).resolve()
    py=Path(dict(s.split("=",1) for s in Path(row["provenance_path"]).read_text().splitlines() if "=" in s)["beliefmap_python"])
    if CONDA.resolve()!=py.resolve():
        raise ValueError("Selected python differs from the historical executable")
    if not root in out.parents or out.is_symlink():
        raise ValueError("Output must be under the isolated research root")
    if args.run and root not in policy.parents:
        raise ValueError("A closed-loop run requires an isolated source snapshot under the research root")
    if checksum(policy/"vlfm/policy/base_objectnav_policy.py")!=row["policy_sha256"]:
        raise ValueError("Every arm requires the exact deployment policy")
    out.mkdir(parents=True,exist_ok=False)
    work=out/"workspace"
    work.mkdir()
    for name in ("config","vlfm","habitat_lab","GroundingDINO","yolov7"):
        item=policy/name
        if not item.exists():
            item=source/name
        if not item.exists():
            raise FileNotFoundError(item)
        (work/name).symlink_to(item)
    (work/"data").mkdir()
    for item in (source/"data").iterdir():
        if item.name!="new_checkpoints":
            (work/"data"/item.name).symlink_to(item)
    hist=historical_runtime(py)
    write_json(out/"historical_runtime.json",hist)
    env=dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join([str(work)]+[s for s in hist["paths"] if s]),
               BMN_AA_POLICY_ROOT=str(policy),
               CUDA_VISIBLE_DEVICES=str(args.gpu),BELIEFMAPNAV_SAM2_WEIGHTS=str(source/"data/sam2.1_b.pt"),
               BELIEFMAPNAV_DISABLE_THINKING="1",start_split=row["global_index"],end_split=str(int(row["global_index"])+1),
               result_path=str(out),gpu_id="0",gpu_num="1",HYDRA_FULL_ERROR="1")
    for k,v in PORTS.items():
        env.setdefault(k,v)
    env.setdefault("OPENAI_API_KEY","local-dummy")
    env.setdefault("OPENAI_BASE_URL","http://127.0.0.1:16000/v1")
    env.setdefault("BELIEFMAPNAV_LLM_MODEL","Qwen/Qwen3.5-9B")
    probe_cmd=[str(CONDA),str(Path(__file__).resolve()),str(root),args.uid,str(out),"--probe","--cohort",args.cohort]
    with (out/"preflight.log").open("x") as log:
        subprocess.run(probe_cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print((out/"selected.json").read_text(),flush=True)
    cmd=[str(CONDA),"-u","-m","vlfm.run","habitat_baselines.test_episode_count=1",
         "habitat.environment.max_episode_steps=500","habitat_baselines.eval.video_option=[]",
         f"habitat_baselines.video_dir={out}/videos","habitat_baselines.torch_gpu_id=0",
         "habitat_baselines.rl.policy.use_vqa=true",f"hydra.run.dir={out}/hydra"]
    observer=Path(__file__).resolve().with_name("aa_observer.py")
    if args.arm=="L":
        if not observer.is_file():
            raise FileNotFoundError(observer)
        cmd=[str(CONDA),"-u","-c",OBSERVER_ENTRY,str(observer),args.uid,str(out/"observer.jsonl"),*cmd[4:]]
    paired = args.arm in {"control","treatment"}
    if paired:
        for name in ("CUPY_SEED","PYTHONHASHSEED"):
            if env.get(name)!="100":
                raise ValueError(f"Missing paired random-stream control {name}=100")
        cmd=[str(CONDA),"-u","-c",PAIRED_ENTRY,str(observer.parent),args.uid,str(out),args.arm,*cmd[4:]]
    write_json(out/"launch.json",dict(uid=args.uid,arm=args.arm,argv=cmd,cwd=str(work),physical_gpu=args.gpu,
                ports={k:env[k] for k in PORTS},python=str(CONDA),policy_root=str(policy),
                policy_sha256=checksum(policy/"vlfm/policy/base_objectnav_policy.py"),
                observer_sha256=checksum(observer) if args.arm=="L" or paired else None,run_requested=args.run,
                paired_source_sha256={n:checksum(observer.with_name(n)) for n in
                    ("closed_loop_gate.py","closed_loop_prefix.py","closed_loop_vqa.py","audit_aa_blacklist_gate.py")} if paired else None,
                paired_seeds={k:env[k] for k in ("CUPY_SEED","PYTHONHASHSEED")} if paired else None))
    if args.run:
        start=time.monotonic()
        with (out/"stdout.log").open("x") as so,(out/"stderr.log").open("x") as se:
            result=subprocess.run(cmd,cwd=work,env=env,stdout=so,stderr=se)
        write_json(out/"exit.json",dict(returncode=result.returncode,elapsed_seconds=time.monotonic()-start))
        result.check_returncode()
        from build_episode_index import close_yaw, results, stdout_records
        finals=results(out/"final_result.txt")
        traces,splits,unfinished,log_sha=stdout_records(out/"stdout.log")
        if (len(finals)!=1 or len(traces)!=1 or unfinished or not traces[0]["policy_steps_contiguous"]
                or traces[0]["metrics"]!=finals[0]["metrics"]
                or not close_yaw(float(finals[0]["metrics"]["start_yaw"]),float(row["expected_yaw"]))):
            raise ValueError("Runtime episode metrics, initial heading or decision sequence do not match the requested identity")
        observed=traces[0]["failure_id"]
        if observed is not None and observed[:2]!=(row["scene_id"],row["episode_id"]):
            raise ValueError(f"Unexpected scene or episode in terminal stdout: {observed[:2]}")
        if splits!={"start_split":[int(row["global_index"])],"end_split":[int(row["global_index"])+1],"last_episodes":[0]}:
            raise ValueError(f"Unexpected actual worker split: {splits}")
        write_json(out/"validated.json",dict(uid=args.uid,steps=traces[0]["action_print_count"],
                stdout_sha256=log_sha,returned_initial_yaw=finals[0]["metrics"]["start_yaw"],splits=splits,
                success=finals[0]["success"],failure_reason=finals[0]["failure_reason"]))


if __name__=="__main__":
    main()
