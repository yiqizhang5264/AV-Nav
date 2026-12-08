"""Exercise the deployed map constructor, per-episode reset and trajectory renderer on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(content):
    return hashlib.sha256(content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy_root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    policy = args.policy_root.resolve()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(policy))
    import cv2
    import numpy as np
    from vlfm.mapping.base_map import BaseMap
    from vlfm.mapping.map_utils import ObstacleMapUpdater

    def new_map():
        return ObstacleMapUpdater(min_height=.2, max_height=1.5, agent_radius=.18)

    def add(floor, values):
        for xy in values:
            floor.update_agent_traj(np.array(xy, dtype=float), .0)

    def snapshot(floor):
        return {k:sha(getattr(floor,k).tobytes()) for k in
                ('_map','_navigable_map','explored_area','_up_stair_map','_down_stair_map','frontiers')}

    def pixels(floor):
        pure_green = np.equal(floor.visualize(), [0,255,0]).all(axis=2)
        return np.asarray(pure_green, dtype=np.uint8)

    # Keep the source files, Python modules and shared class storage outside other jobs.
    if BaseMap._camera_positions:
        raise ValueError('Expected a fresh interpreter')
    floors = [new_map()]
    floors[0].reset()
    first = floors[0]
    add(first, [(0,0),(0,1)])
    assert len(BaseMap._camera_positions) == 0
    # As in ordinary secondary-floor allocation, __init__ runs without reset().
    floors.append(new_map())
    before = floors[1]
    previous = [(-4,1),(-4,3),(-2,3),(-1,4)]
    add(before, previous)
    old = pixels(before)
    # At an episode boundary the deployed policy resets only the first map.
    first.reset()
    del floors[1:]
    add(first, [(0,0),(0,-1)])
    new = new_map()
    shared_before_write = new._camera_positions is BaseMap._camera_positions
    new_cache_initial_empty = new._traj_vis._cached_path_mask is None
    assert shared_before_write and new_cache_initial_empty
    assert new._traj_vis is not before._traj_vis
    assert len(first._camera_positions) == 2 and len(new._camera_positions) == 4
    assert not np.shares_memory(new._map, before._map)
    inherited = pixels(new)
    current = [(5,-3),(5,-2)]
    add(new, current)
    # This controls constructor ownership only, using the real rendering and update code.
    private = new_map()
    private._camera_positions = []
    add(private, current)
    pre = snapshot(new)
    assert pre == snapshot(private)
    original = pixels(new)
    clean = pixels(private)
    assert pre == snapshot(new) == snapshot(private)
    # Resetting just the incremental painter must not cure shared input positions.
    new._traj_vis.reset()
    cache_only = pixels(new)
    assert np.array_equal(cache_only, original)
    assert np.array_equal(old, inherited)
    assert len(private._camera_positions) == 2 and len(new._camera_positions) == 6
    # Verify an interpolated bridge halfway between unrelated stored endpoints.
    midpoint = (np.array(previous[-1]) + current[0]) / 2
    probe_y, probe_x = new._traj_vis._metric_to_pixel(midpoint)
    assert original[probe_y,probe_x] and not clean[probe_y,probe_x]
    files = ['mapping/base_map.py', 'mapping/traj_visualizer.py', 'mapping/map_utils.py',
             'mapping/obstacle_map.py', 'policy/base_objectnav_policy.py', 'policy/itm_policy.py']
    report = dict(test_type='constructed CPU example using deployed classes; not historical pose telemetry',
                  policy_root=str(policy), source_sha256={f:sha((policy/'vlfm'/f).read_bytes()) for f in files},
                  source_sha256_lf={f:sha((policy/'vlfm'/f).read_bytes().replace(b'\r\n',b'\n')) for f in files},
                  per_episode_first_map_positions=len(first._camera_positions),
                  inherited_positions_before_any_new_write=len(previous), new_floor_poses=current, old_floor_poses=previous,
                  independent_painters=new._traj_vis is not before._traj_vis,
                  fresh_floor_has_empty_painter_cache=new_cache_initial_empty,
                  shared_positions_before_write=shared_before_write,
                  old_green_pixels=int(old.sum()), inherited_green_before_any_new_write=int(inherited.sum()),
                  actual_green_after_two_updates=int(original.sum()), private_green_after_two_updates=int(clean.sum()),
                  spurious_green_pixels=int(np.count_nonzero(original.astype(bool) & ~clean.astype(bool))),
                  inherited_input_not_painter_cache=np.array_equal(original,cache_only),
                  bridge_midpoint_xy_m=midpoint.tolist(), bridge_midpoint_row_col=[int(probe_y),int(probe_x)],
                  bridge_pixel=dict(as_deployed=int(original[probe_y,probe_x]),private=int(clean[probe_y,probe_x])),
                  geometry_hashes_before_and_after_visualize=pre)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k:v for k,v in report.items() if 'green' in k or 'cache' in k or 'bridge_pixel'==k}))


if __name__=='__main__':
    main()
