"""Carry two verified P0-2 comparisons forward. No worker state crosses devices."""
import fcntl
from pathlib import Path
import subprocess


def prepare(prior, out, pilot, verify):
    lock = (prior / "run.lock").open("r")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (prior == out or prior.parent != out.parent
            or pilot.read(prior / "pause.request")["destination"] != str(out)):
        raise ValueError("Missing exclusive transfer reservation")
    launch = pilot.read(prior / "launch_supervisor.json")
    original = Path(launch["argv"][2]).parent
    here = Path(__file__).resolve().parent
    frozen = {}
    for name in ("source_pair", "online_surface_pilot", "pilot_common_qwen", "paired_trace",
                 "paired_audit", "voxel_memory", "p02_development", "services", "continue_fit", "cohort_wave"):
        module = name + ".py"
        frozen[module] = pilot.digest(original / module)
        if pilot.digest(here / module) != frozen[module]:
            raise ValueError("Frozen dependency changed: " + module)
    proofs = verify(prior, pilot)
    if set(proofs) != {"0", "1"} or len(list(prior.glob("*/*/attempt_*/record.json"))) != 4:
        raise ValueError("Expected two complete pairs and no other terminal arms")
    labels = ["registration.json", "service_identity.json"]
    for i in range(2):
        folder = f"{i:03d}"
        comparison = pilot.read(prior / folder / "comparison.json")
        for name in ("control", "candidate"):
            worker = pilot.read(Path(comparison[name]).parent / "launch.json")
            if worker["gpu"] != 3 or worker["render_gpu"] is not None:
                raise ValueError("Unexpected inherited hardware")
        labels.append(folder + "/comparison.json")
    for label in labels:
        dest = out / label
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write((prior / label).read_bytes())
        if pilot.digest(dest) != pilot.digest(prior / label):
            raise ValueError("Transferred evidence mismatch: " + label)
    device = subprocess.check_output(["nvidia-smi", "-i", "2",
              "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader"], text=True).strip()
    pilot.locked_plan(out / "transfer.json", dict(origin=str(prior), original_commit=launch["commit"],
        protocol_sha=pilot.digest(prior / "protocol.json"), inherited_pair_hashes=proofs,
        services_sha=pilot.digest(prior / "service_identity.json"), unchanged_code=frozen,
        device=device, gpu2_offsets=list(range(2,16)), inherited_offsets=[0,1],
        provenance="Only comparisons 000 and 001 inherited. No cache, partial arm or retry marker copied. "
                   "From 002, Qwen, renderer and policy share physical GPU2. Compare timing within placement."))
    return lock
