"""Run BeliefMapNav on an isolated, identity-checked HM3D source episode."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time


ROOT = Path("/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research")
REF = ROOT / "experiments/aa_wave1_20261203_01"
POLICY = REF / "runtime"
HIST = REF / "arms/ep83_A0/historical_runtime.json"
SCRIPTS = REF / "harness/beliefmapnav_failure_research/scripts"
PYTHON = "/home/zyq/miniconda3/envs/vlfm/bin/python"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def verify_active_dataset(work, identity, dst):
    from habitat.datasets import make_dataset
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(dict(type="ObjectNav-v1", split=identity["split"],
        data_path=str(work/"hm3d_source"/"{split}.json.gz"), content_scenes=["*"],
        scenes_dir=str(work/"data/scene_datasets")))
    dataset = make_dataset(cfg.type, config=cfg)
    ep = dataset.episodes[identity["row_index"]]
    points = [[str(g.object_id), [list(v.agent_state.position) for v in g.view_points]]
              for g in ep.goals]
    live = dict(scene=Path(ep.scene_id).name.split(".")[0], index=str(ep.episode_id),
                category=ep.object_category, start_position=list(ep.start_position),
                start_rotation=list(ep.start_rotation), goal_views_sha=canonical(points))
    expected = dict(scene=identity["scene"], index=str(identity["row_index"]),
                    category=identity["category"], start_position=identity["start_position"],
                    start_rotation=identity["start_rotation"], goal_views_sha=identity["goal_views_sha"])
    if live != expected:
        raise ValueError(f"Live Habitat selection mismatch: {live} vs {expected}")
    save(dst/"selected_live.json", live)


def canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                        separators=(",", ":")).encode()).hexdigest()


def worker(dst, arm, cap):
    runtime = json.loads(HIST.read_text())
    sys.path[:] = [str(Path.cwd()), str(Path(__file__).resolve().parents[2]), str(SCRIPTS),
                   *filter(None, runtime["paths"])]
    import importlib.util
    for module, origin in runtime["origins"].items():
        if importlib.util.find_spec(module).origin != origin:
            raise RuntimeError("Unexpected import origin for " + module)
    if Path(importlib.util.find_spec("vlfm").origin).resolve() != POLICY/"vlfm/__init__.py":
        raise RuntimeError("Wrong policy import")
    ident = json.loads((dst/"identity.json").read_text())
    verify_active_dataset(Path.cwd(), ident, dst)
    if arm == "passive":
        from aa_observer import install
        install(dst/"events.jsonl", f"{ident['scene']}:{ident['row_index']}")
    elif arm in ("frontier_shadow","frontier_align"):
        from research.chapter4.frontier_alignment import install
        install(arm.removeprefix("frontier_"),dst/"ch4_frontier.jsonl",step_budget=cap)
    elif arm=="route_shadow":
        from research.chapter4.route_inputs import install
        install(dst/"ch4_route.jsonl")
    elif arm in ("memory_pilot_shadow", "memory_pilot_latest", "memory_pilot_spatial", "memory_pilot_opposite_one"):
        from research.chapter4.online_surface_pilot import install
        install(arm, dst, cap)
    elif arm.startswith("linked_"):
        from research.chapter4.linked_policy import install
        install(arm,dst,cap)
    elif arm != "baseline":
        from research.chapter4.live_adapter import install
        install("baseline" if arm=="sham" else arm, dst, cap)
    if os.environ.get("CH4_NATIVE_VOXEL_MEMORY")!="1":
        from research.chapter4.voxel_memory import install
        install(dst)
    if arm.startswith("memory_pilot_") and os.environ.get("CH4_PILOT_QWEN_CACHE"):
        from research.chapter4.pilot_common_qwen import install
        install(os.environ["CH4_PILOT_QWEN_CACHE"], dst)
    if os.environ.get("CH4_PAIRED_TRACE")=="1":
        from research.chapter4.paired_trace import install
        install(dst,ident["episode_sha256"])
    if os.environ.get("CH4_INITIAL_FORK"):
        from research.chapter4.initial_view_fork import install
        install(os.environ["CH4_INITIAL_FORK"],dst)
    options = [f"habitat.dataset.data_path={Path.cwd()}/hm3d_source/{ident['split']}.json.gz",
               f"habitat.dataset.split={ident['split']}", f"habitat_baselines.eval.split={ident['split']}",
               "habitat_baselines.test_episode_count=1",f"habitat.environment.max_episode_steps={cap}",
               "habitat_baselines.eval.video_option=[]","habitat_baselines.torch_gpu_id=0",
               "habitat_baselines.rl.policy.use_vqa=true",f"hydra.run.dir={dst}/hydra"]
    if os.environ.get("CH4_RENDER_PHYSICAL_GPU"):
        options.append("habitat.simulator.habitat_sim_v0.gpu_device_id=1")
    save(dst/"hydra_overrides.json", options)
    sys.argv = ["vlfm.run", *options]
    runpy.run_module("vlfm.run", run_name="__main__", alter_sys=True)


def run_arm(dst, scene, index, split, arm, cap, gpu):
    dst.mkdir(parents=True, exist_ok=False)
    work = dst/"workspace"
    work.mkdir()
    for name in ("config", "vlfm", "habitat_lab", "GroundingDINO", "yolov7"):
        (work/name).symlink_to(POLICY/name)
    (work/"data").mkdir()
    for resource in (POLICY/"data").iterdir():
        if resource.name != "new_checkpoints":
            (work/"data"/resource.name).symlink_to(resource.resolve())
    dsroot = POLICY/"data/datasets/objectnav/hm3d/v1"/split
    shard = dsroot/"content"/(scene+".json.gz")
    ds = work/"hm3d_source"
    (ds/"content").mkdir(parents=True)
    (ds/(split+".json.gz")).symlink_to((dsroot/(split+".json.gz")).resolve())
    (ds/"content"/shard.name).symlink_to(shard.resolve())
    data = read_gzip(shard)
    ep = data["episodes"][index]
    key = Path(ep["scene_id"]).name + "_" + ep["object_category"]
    goals = [[str(g["object_id"]),[v["agent_state"]["position"] for v in g["view_points"]]]
             for g in data["goals_by_category"][key]]
    if not any(g[1] for g in goals):
        raise ValueError("No legal views")
    save(dst/"identity.json",dict(split=split,scene=scene,row_index=index,raw_episode_id=ep["episode_id"],
         category=ep["object_category"], start_position=ep["start_position"],start_rotation=ep["start_rotation"],
         episode_sha256=canonical(ep),goal_views_sha=canonical(goals),shard=str(shard.resolve()),
         shard_sha256=digest(shard),split_root_sha256=digest(dsroot/(split+".json.gz"))))
    hist = json.loads(HIST.read_text())
    render_gpu=os.environ.get("CH4_RENDER_PHYSICAL_GPU")
    if render_gpu is not None and (not render_gpu.isdigit() or int(render_gpu)==gpu):
        raise ValueError("The optional dedicated renderer must be on a different physical GPU")
    visible=str(gpu) if render_gpu is None else f"{gpu},{render_gpu}"
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=visible, PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED="100", CUPY_SEED="100", gpu_id="0",gpu_num="1",
               start_split=str(index),end_split=str(index+1),result_path=str(dst),
               BELIEFMAPNAV_SAM2_WEIGHTS=str(POLICY/"data/sam2.1_b.pt"), BELIEFMAPNAV_DISABLE_THINKING="1",
               HYDRA_FULL_ERROR="1", PYTHONPATH=os.pathsep.join([str(work),*filter(None,hist["paths"])]))
    cmd=[PYTHON,"-u",str(Path(__file__).resolve()),"worker",str(dst),arm,str(cap)]
    save(dst/"launch.json",dict(cmd=cmd,commit=subprocess.check_output(["git","-C",str(Path(__file__).parent),
         "rev-parse","HEAD"],text=True).strip(),cwd=str(work),gpu=gpu,render_gpu=render_gpu,arm=arm,step_budget=cap,
         source_manifest=digest(REF/"source_manifest.json"),runtime=digest(HIST),
         ports={k:env.get(k) for k in ("YOLOV7_PORT","GROUNDING_DINO_PORT","SAM_PORT","OPENAI_BASE_URL")},
         policy_sha256=digest(POLICY/"vlfm/policy/base_objectnav_policy.py")))
    start=time.monotonic()
    with (dst/"worker.log").open("xb") as log:
        proc=subprocess.run(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
    status=dict(returncode=proc.returncode,seconds=time.monotonic()-start,arm=arm,cap=cap)
    save(dst/"exit.json",status)
    proc.check_returncode()
    if (dst/"failed_requests.jsonl").exists():
        raise RuntimeError("At least one model request failed; retain attempt as a service failure")
    sys.path.insert(0,str(SCRIPTS))
    from build_episode_index import results
    finals=results(dst/"final_result.txt")
    steps=re.findall(r"Step: (\d+) \| Mode: ([^|]+) \| Action: (\d+)",(dst/"worker.log").read_text(errors="replace"))
    if len(finals)!=1 or not steps or [int(t) for t,_,_ in steps]!=list(range(len(steps))):
        raise ValueError("Incomplete terminal metrics or step sequence")
    save(dst/"outcome.json",dict(identity=f"{scene}:{index}",metrics=finals[0],steps=len(steps),
         action_sha256=hashlib.sha256(bytes(int(a) for _,_,a in steps)).hexdigest(),
         action_mode_sha256=canonical(steps),truncated_protocol=cap!=500,
         actions=[int(a) for _,_,a in steps],elapsed_s=status["seconds"]))


if __name__=="__main__":
    if sys.argv[1]=="worker":
        worker(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("dst", type=Path)
        p.add_argument("scene")
        p.add_argument("index",type=int)
        p.add_argument("--split",choices=("train","val"),default="train")
        p.add_argument("--arm",choices=("baseline","passive","sham","shared","evidence","direct","active","fixed","history_active",
                       "one_frontier","one_direct","one_review","frontier_shadow","frontier_align","route_shadow",
                       "linked_shadow","linked_memory","linked_forward","linked_active",
                       "memory_pilot_shadow","memory_pilot_latest","memory_pilot_spatial","memory_pilot_opposite_one"),required=True)
        p.add_argument("--cap",type=int,default=500)
        p.add_argument("--gpu",type=int,required=True)
        a=p.parse_args()
        run_arm(a.dst.resolve(),a.scene,a.index,a.split,a.arm,a.cap,a.gpu)
