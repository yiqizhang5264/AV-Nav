"""Resume a frozen source_pair trial with separately sealed outputs.

One CLI invocation handles one source data row and one arm. A caller can
schedule these independent units successively, or on separate GPU locks.
"""
import argparse
import atexit
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

from resume_episode import canonical_hash,file_hash,reserve_run
from service_generation import immutable_hash,resolve_service


def load_native(path):
    s=importlib.util.spec_from_file_location("frozen_source_pair",path)
    mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod)
    return mod


def child(path,output,arm,cap,mode,candidate=None):
    from diagnostic_output import install
    if candidate:
        from frozen_candidate import install as install_candidate
    runner=load_native(path)
    run=runner.runpy.run_module
    def launch(module,*args,**kwargs):
        if module=="vlfm.run":
            undo=install(mode)
            if candidate:
                install_candidate(*candidate,output)
            @atexit.register
            def report():
                with (output/"output_counters.json").open("x") as f:
                    json.dump(dict(mode=mode,collage_writes_suppressed=undo()),f)
        return run(module,*args,**kwargs)
    runner.runpy.run_module=launch
    runner.worker(output,"baseline" if candidate else arm,cap)


def execute(a):
    path=a.runner.resolve()
    runner=load_native(path)
    spec=json.loads(a.spec.read_bytes())
    mode=spec["output_mode"]
    adapter=(hashlib.sha256(b"native-output").hexdigest() if mode=="native" else file_hash(Path(__file__).with_name("diagnostic_output.py")))
    planhash=immutable_hash(a.services)
    # Older archived pilot specs used full plan hashes, including lease PIDs.
    # They remain readable; reusable production specs fingerprint weights and
    # launch settings, and record the actual generation for each attempt.
    if spec["service_revision_sha256"]!=planhash:
        planhash=canonical_hash([file_hash(x/"plan.json") for x in a.services])
    shard=Path(spec["source"]).resolve()
    row=runner.read_gzip(shard)["episodes"][spec["row_index"]]
    raw_sha=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
    if raw_sha!=spec["row_sha256"] or canonical_hash(row)!=spec["canonical_episode_sha256"] or file_hash(shard)!=spec["shard_sha256"]:
        raise ValueError("Dataset row differs from frozen sources")
    if runner.digest(runner.HIST)!=spec["runtime_sha256"] or runner.digest(runner.REF/"source_manifest.json")!=spec["source_manifest_sha256"]:
        raise ValueError("Native imports and/or source manifest changed")
    import subprocess
    commit=subprocess.check_output(["git","-C",str(path.parent),"rev-parse","HEAD"],text=True).strip()
    if commit!=spec["runner_commit"] or runner.digest(runner.POLICY/"vlfm/policy/base_objectnav_policy.py")!=spec["policy_sha256"]:
        raise ValueError("Runner or policy changed")
    if adapter!=spec["adapter_sha256"] or planhash!=spec["service_revision_sha256"]:
        raise ValueError("Output adapter or services differ")
    candidate=[]
    if spec["arm"]=="frozen_candidate":
        from frozen_candidate import verify
        candidate=[spec["candidate_artifact"],spec["candidate_artifact_sha256"]]
        manifest=verify(*candidate)
        if manifest["shared_services_sha256"]!=planhash or manifest["native_environment_sha256"]!=spec["native_environment_sha256"]:
            raise ValueError("Frozen candidate uses different native services or environment")
    # Model snapshots and generations are part of these frozen service plans.
    # Refuse an expired lease even if an unrelated process inherited its port.
    for k in ("render_gpu","voxel_memory_mode"):
        if k not in spec:raise ValueError("Missing runtime field "+k)
    if a.check_only:
        [resolve_service(f) for f in a.services]
        print("verified frozen input, runner, adapter, model leases and canonical dataset origin");return
    import yaml
    def native(worker_out,frozen):
        os.environ.update(OPENAI_API_KEY="local",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        os.environ["CH4_RENDER_PHYSICAL_GPU"]=str(frozen["render_gpu"])
        os.environ["CH4_NATIVE_VOXEL_MEMORY"]="1" if frozen["voxel_memory_mode"]=="native" else "0"
        real=runner.subprocess.run
        def proxy(cmd,*args,**kwargs):
            if isinstance(cmd,list) and len(cmd)>5 and cmd[2]==str(path) and cmd[3]=="worker":
                call=[*cmd[:2],str(Path(__file__).resolve()),"worker",str(path),*cmd[4:],mode,*candidate]
                runner.save(worker_out/"output_worker.json",dict(actual=call))
                return real(call,*args,**kwargs)
            return real(cmd,*args,**kwargs)
        with a.lock.open("r+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            leases=[resolve_service(f) for f in a.services]
            for folder in leases:os.environ.update(json.loads((folder/"ready.json").read_bytes())["env"])
            runner.subprocess.run=proxy
            try:runner.run_arm(worker_out,frozen["scene"],frozen["row_index"],frozen["split"],frozen["arm"],frozen["step_budget"],a.gpu)
            finally:runner.subprocess.run=real
        runner.save(worker_out/"service_generation.json",{str(f):file_hash(f/"plan.json") for f in leases})
        seed=yaml.safe_load((worker_out/"hydra/.hydra/config.yaml").read_text())["habitat"]["seed"]
        counters=json.loads((worker_out/"output_counters.json").read_bytes())
        if counters["mode"]!=mode:raise ValueError("Output mode changed")
        if candidate and json.loads((worker_out/"candidate_runtime.json").read_bytes())["artifact_sha256"]!=candidate[1]:
            raise ValueError("Candidate was not installed in the actual native process")
        return dict(seed=seed,service_revision_sha256=planhash,output_mode=mode,adapter_sha256=adapter,row_sha256=raw_sha)
    label,out=reserve_run(a.slot,spec,native)
    print(label,out)


if __name__=="__main__":
    if sys.argv[1]=="worker":
        child(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],int(sys.argv[5]),sys.argv[6],sys.argv[7:] or None)
    else:
        p=argparse.ArgumentParser(description=__doc__)
        for name in ("runner","spec","slot","lock"):p.add_argument(name,type=Path)
        p.add_argument("--services",type=Path,nargs="+",required=True);p.add_argument("--gpu",type=int,required=True)
        p.add_argument("--check-only",action="store_true");execute(p.parse_args())
