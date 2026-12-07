"""Conditional CPU check of four same-pose masks at the frozen deployment's class-cloud gate."""
import argparse
import csv
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
from depth_camera_filtering import filter_depth


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, payload, sam, destination):
    deployment = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    sys.path[:0] = [str(deployment), str(root / "checkout/beliefmapnav_failure_research/scripts")]
    from replay_full_opportunities import run_config
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    with (root / "data/episode_master_index.csv").open() as handle:
        index = {r["episode_uid"]: r for r in csv.DictReader(handle)}
    source = Path(inspect.getfile(ObjectPointCloudMap))
    assert source.is_relative_to(deployment)
    results = []
    for item in map(json.loads, sam.read_text().splitlines()):
        uid, step = item["uid"], item["t"]
        name = f"{uid.replace(':','_')}_{step}.npz"
        _, settings, _ = run_config(Path(index[uid]["provenance_path"]).with_name("stderr.log"))
        def camera(field):
            return settings["habitat.simulator.agents.main_agent.sim_sensors.depth_sensor." + field]
        low, high = camera("min_depth"), camera("max_depth")
        width, height = camera("width"), camera("height")
        assert camera("normalize_depth")
        focal = width / (2*np.tan(np.deg2rad(camera("hfov"))/2))
        erode = settings["habitat_baselines.rl.policy.object_map_erosion_size"]
        with np.load(payload/name) as arr:
            depth = arr["depth_m"].astype(np.float32).squeeze()
            mask = (arr["mask"].squeeze() > 0).astype(np.uint8)
        assert depth.shape == mask.shape == (height, width)
        assert int(mask.sum()) == item["mask_px"]
        assert np.isfinite(depth).all()
        depth = (depth.clip(low,high) - low)/(high - low)
        depth = filter_depth(depth, blur_type=None)
        result = dict(uid=uid,t=step,source_payload_sha256=sha(payload/name),
                      mask_pixels=int(mask.sum()),original_class_gate=item["original_class_gate"],
                      too_offset=item["too_offset"],mask_iou=item["mask_iou"],
                      params=dict(min_depth=low,max_depth=high,hfov=camera("hfov"),focal=focal,erosion=erode),
                      trials=[])
        for seed in (0,1,2,3,4):
            mapper=ObjectPointCloudMap(erode)
            mapper.reset()
            extract=mapper._extract_object_cloud
            diagnostic={}
            def observe(*args):
                points=extract(*args)
                diagnostic["cluster_size"]=len(points)
                diagnostic["nearest_3d_m"]=float(np.min(np.linalg.norm(points,axis=1))) if len(points) else None
                return points
            mapper._extract_object_cloud=observe
            np.random.seed(seed)
            # update_map tests distance in full XYZ from the camera. Rigid transforms
            # preserve it, so identity is sufficient for this isolated acceptance test.
            mapper.update_map("chair",depth,mask,np.eye(4),low,high,focal,focal)
            count=len(mapper.clouds.get("chair",[]))
            result["trials"].append(dict(seed=seed,written=count,**diagnostic))
        results.append(result)
    assert len(results)==4
    with destination.open("x",encoding="utf-8") as f:
        json.dump(dict(deployed_map=str(source),map_sha256=sha(source),depth_filter_sha256=sha(Path(inspect.getfile(filter_depth))),
                       script_sha256=sha(Path(__file__)),sam_summary_sha256=sha(sam),
                       frame="camera-centred rigid coordinates; no world goal/stop inferred",
                       conditioned_on="single provided SAM mask; passed application class/verification gate; no VQA implied",
                       seeds=[0,1,2,3,4],results=results),f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ["root","payload","sam","destination"]:parser.add_argument(arg,type=Path)
    run(**vars(parser.parse_args()))
