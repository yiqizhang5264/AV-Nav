"""Resume the immutable P0-2 pilot, checking rendering outside each navigation worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace


def smoke():
    import habitat_sim as h
    cfg = h.SimulatorConfiguration()
    cfg.scene_id = "NONE"
    cfg.gpu_device_id = 0
    agent = h.AgentConfiguration()
    sensor = h.CameraSensorSpec()
    sensor.uuid = "rgb"
    sensor.sensor_type = h.SensorType.COLOR
    sensor.resolution = [64, 64]
    agent.sensor_specifications = [sensor]
    with h.Simulator(h.Configuration(cfg, [agent])) as sim:
        image = sim.get_sensor_observations()["rgb"]
        if image.shape[:2] != (64, 64):
            raise RuntimeError("Unexpected offscreen output")
    print("RENDER_OK", image.shape, os.environ["CUDA_VISIBLE_DEVICES"], flush=True)


class NotReady(Exception):
    pass


def ensure_pairs(out, pilot):
    rows = pilot.read(out / "registration.json")["rows"]
    proofs = {}
    for row in rows:
        offset = row["offset"]
        path = out / f"{offset:03d}" / "comparison.json"
        if not path.exists():
            continue
        result = pilot.read(path)
        if result["uid"] != row["uid"] or offset != len(proofs) or result["status"] != "bound":
            raise ValueError("Non-contiguous or unbound prior results require inspection")
        left, right = [Path(result[k]) for k in ("control", "candidate")]
        if pilot.report_pair(left, right) != result:
            raise ValueError("Cannot reproduce earlier comparison")
        proofs[str(offset)] = pilot.digest(path)
    return proofs


def startup_failure(attempt):
    log = attempt / "worker.log"
    prefix = attempt / "prefix.jsonl"
    if not log.exists() or (prefix.exists() and prefix.stat().st_size):
        return False
    text = log.read_text(errors="replace")
    return ("unable to find CUDA device" in text and "Unable to create windowless context" in text
            and "Step:" not in text and not (attempt / "record.json").exists())


def open3d_init_oom(attempt):
    prefix = attempt / "prefix.jsonl"
    log = attempt / "worker.log"
    if not log.is_file() or not prefix.is_file() or prefix.stat().st_size or (attempt / "record.json").exists():
        return False
    text = log.read_text(errors="replace")
    return ("Step:" not in text and "[Open3D Error]" in text
            and "CUDA runtime error: out of memory" in text
            and "MemoryManagerCUDA.cpp" in text and "openfusion/state.py" in text)


def resource_failures(folder):
    return sum((p / "resource_interruption.json").exists() or open3d_init_oom(p)
               for p in folder.glob("attempt_*"))


def split_lease(root, state, script, kind, previous, placement, event):
    """Renew the registered split placement without treating a busy port as an episode failure."""
    import errno
    import json
    import socket
    from continue_fit import lease_running, spawn
    from services import free, ready

    device = placement[kind + "_gpu"]
    endpoints = [17660] if kind == "qwen" else [17661, 17662]
    for d in [*sorted(root.glob("renew_" + kind + "_*"), reverse=True), previous]:
        if not (d / "plan.json").exists() or (d / "released.json").exists():
            continue
        plan = json.loads((d / "plan.json").read_text())
        if time.time() > plan["start"] + plan["lease_s"] + 30:
            continue
        if any(v["gpu"] != device for v in plan["ports"].values()):
            return None
        return d if lease_running(d, kind) else None
    if free(device) < (21900 if kind == "qwen" else 6100) or not ready(14181, "gdino"):
        return None
    for port in endpoints:
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            event("waiting_for_port", port=port, service=kind)
            return None
    dest = root / f"renew_{kind}_{time.time_ns()}"
    log = state / (dest.name + ".log")
    args = [sys.executable, "-u", str(script), str(dest), "--qgpu", str(placement["qwen_gpu"]),
            "--vision-gpu", str(placement["vision_gpu"]), "--base", "17660", "--seconds", "43200",
            "--kind", kind, "--memory-fraction", "0.44"]
    proc = spawn(args, log)
    print("LEASE", kind, proc.pid, dest, flush=True)
    for _ in range(125):
        if lease_running(dest, kind):
            return dest
        if proc.poll() is not None:
            if "[Errno 98] Address already in use" in log.read_text(errors="replace"):
                event("waiting_for_port", service=kind, log=str(log))
                return None
            raise RuntimeError(f"Service startup exited. Inspect {dest} and its supervisor log")
        time.sleep(5)
    raise TimeoutError(f"Service startup deadline: {dest}")


def resume(folder, prior=None):
    from p02_service_retry import validate, read, startup_oom
    out = folder.parent
    origin = prior or out
    session = read(origin / "launch_supervisor.json")
    validate(origin, session)
    argv = session["argv"]
    gpu = 2 if prior else 3
    src = Path(__file__).resolve().parent if prior else Path(argv[2]).parent
    if prior and (out / "protocol.json").exists():
        # Keep the registered controller, worker and all navigation code byte-pinned.
        deployed = read(out / "launch_supervisor.json")
        src = Path(deployed["cwd"]) / "research/chapter4"
        rev = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
        if (rev != deployed["commit"] or rev != read(out / "protocol.json")["commit"]
                or subprocess.check_output(["git", "-C", str(src), "status", "--porcelain"])):
            raise RuntimeError("Frozen GPU2 runner has changed")
    sys.path.insert(0, str(src))
    import run_online_surface_pilot as pilot
    from continue_fit import lease_running
    from services import ready
    if Path(pilot.__file__).resolve() != src / "run_online_surface_pilot.py" or Path.cwd() != src.parents[1]:
        raise RuntimeError("Expected registered runner and worktree")
    if pilot.digest(src / "online_surface_pilot.py") != read(origin / "protocol.json")["policy_sha"]:
        raise RuntimeError("Policy changed")
    if prior:
        from p02_device_transfer import prepare
        # Retain this file descriptor while the continuation owns the original queue.
        original_lock = prepare(prior, out, pilot, ensure_pairs)
    opts = SimpleNamespace(registry=out / "registration.json", services=Path(argv[4]), out=out, policy_gpu=gpu,
                           development_cohorts=Path(argv[7]))
    proofs = ensure_pairs(out, pilot)
    pilot.save(folder / "verified_prior.json", proofs)
    print("PRIOR_PAIRS", len(proofs), flush=True)
    natural, arm, lease = pilot.run_natural, pilot.run_arm, pilot.lease
    minimum = read(origin / "protocol.json")["minimum_free_mib"]
    placement = None
    if (folder / "placement_amendment.json").is_file():
        placement = read(folder / "placement_amendment.json")
        if (not prior or placement["original_protocol_sha"] != pilot.digest(out / "protocol.json")
                or [placement[k + "_gpu"] for k in ("policy", "render", "qwen", "vision")] != [2, 2, 3, 1]
                or any(pilot.digest(out / k / "comparison.json") != v
                       for k, v in placement["prior_hashes"].items())):
            raise ValueError("Split service placement does not match the registered queue")
    leases = {}
    cooldown = 0.
    failures = {"service": 0, "egl": 0}
    available_since = None

    def event(name, **values):
        obj = dict(event=name, time=time.time(), policy_gpu=gpu, **values)
        pilot.replace_json(folder / "state.json", obj)
        with (folder / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(obj) + "\n")

    def checked_lease(root, state, script, kind, previous):
        if placement:
            leases[kind] = split_lease(root, state, script, kind, previous, placement, event)
        else:
            leases[kind] = lease(root, state, script, kind, previous)
        return leases[kind]

    def render_then_run(dest, *args, **kwargs):
        if args[-1] != gpu or os.environ.get("CH4_RENDER_PHYSICAL_GPU") is not None:
            raise RuntimeError("Dispatch and colocated renderer disagree")
        mem = pilot.free(gpu)
        if mem < minimum:
            raise NotReady("gpu_after_lease")
        ttl = {}
        for k, path in leases.items():
            spec = read(path / "plan.json")
            if placement and any(v["gpu"] != placement[k + "_gpu"] for v in spec["ports"].values()):
                raise ValueError("Unexpected service GPU")
            ttl[k] = int(spec["start"] + spec["lease_s"] - time.time())
            if ttl[k] < (2100 if prior else 120) or not lease_running(path, k):
                raise NotReady("service_expiring_" + k)
        if not ready(14181, "gdino"):
            raise NotReady("dino")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
        log = folder / f"render_{time.time_ns()}.log"
        event("preflight", free_mib=mem, lease_remaining_s=ttl, log=log.name)
        try:
            with log.open("xb") as stream:
                proc = subprocess.run([sys.executable, "-B", __file__, "--smoke"], env=env,
                                      stdout=stream, stderr=subprocess.STDOUT, timeout=60)
        except subprocess.TimeoutExpired:
            raise NotReady("render_timeout")
        if proc.returncode or "RENDER_OK" not in log.read_text(errors="replace"):
            raise NotReady("render_failed")
        if pilot.free(gpu) < minimum:
            raise NotReady("gpu_after_render")
        event("running", attempt=str(dest), lease_remaining_s=ttl)
        return arm(dest, *args, **kwargs)

    def guarded(a, row, which, split, **kwargs):
        nonlocal cooldown, available_since
        if (out / "pause.request").exists():
            event("paused")
            raise SystemExit(0)
        where = out / f"{row['offset']:03d}" / which
        if any(where.glob("attempt_*/record.json")):
            return natural(a, row, which, split, **kwargs)
        if time.monotonic() < cooldown:
            return None
        mem = pilot.free(gpu)
        if mem < minimum:
            available_since = None
            event(f"waiting_for_gpu{gpu}", uid=row["uid"], arm=which, free_mib=mem, minimum_mib=minimum)
            return None
        if available_since is None:
            available_since = time.monotonic()
            event("confirming_free_memory", uid=row["uid"], arm=which, free_mib=mem)
            return None
        if time.monotonic() - available_since < 14:
            return None
        if resource_failures(where) > 2:
            raise RuntimeError("GPU or transport retries exhausted for " + str(where))
        if placement and row["offset"] not in placement["remaining_offsets"]:
            raise ValueError("Attempt outside registered split placement")
        before = set(where.glob("attempt_*"))
        leases.clear()
        try:
            record = natural(a, row, which, split, **kwargs)
            available_since = None
            if record is not None:
                event("completed_arm", record=str(record))
            elif not all(leases.get(k) for k in ("qwen", "vision")):
                event("waiting_for_services", ready=[k for k,v in leases.items() if v])
            else:
                event("native_retry", uid=row["uid"], arm=which)
            return record
        except NotReady as exc:
            reason = str(exc)
            if not reason.startswith("render_"):
                event(reason)
                return None
            kind = "egl"
        except subprocess.CalledProcessError:
            new = set(where.glob("attempt_*")) - before
            if len(new) == 1 and open3d_init_oom(next(iter(new))):
                count = resource_failures(where)
                event("open3d_init_oom", attempt=str(next(iter(new))), failures=count,
                      free_mib=pilot.free(gpu))
                if count > 2:
                    raise
                available_since = None
                cooldown = time.monotonic() + 60 * count
                return None
            if len(new) != 1 or not startup_failure(next(iter(new))):
                raise
            kind, reason = "egl", "lost_context_before_first_action"
        except RuntimeError as exc:
            if not str(exc).startswith("Service startup exited. Inspect "):
                raise
            print("RuntimeError: " + str(exc), flush=True)
            if not startup_oom(folder / "supervisor.log", opts.services):
                raise
            kind, reason = "service", "startup_oom"
        failures[kind] += 1
        if failures[kind] > 3:
            event("stopped_after_repeated_startup_failure", reason=reason)
            raise RuntimeError(reason)
        delay = 300 * 2 ** (failures[kind] - 1)
        event("startup_backoff", reason=reason, seconds=delay)
        cooldown = time.monotonic() + delay
        return None

    # Process-local dispatch hooks. The fixed source_pair.py runs in a fresh interpreter.
    pilot.run_natural, pilot.run_arm, pilot.lease = guarded, render_then_run, checked_lease
    pilot.run(opts)
    event("finished", pairs=read(out / "complete.json")["pairs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--resume", type=Path)
    parser.add_argument("--gpu2-from", type=Path)
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        resume(args.resume.resolve(), args.gpu2_from.resolve() if args.gpu2_from else None)
