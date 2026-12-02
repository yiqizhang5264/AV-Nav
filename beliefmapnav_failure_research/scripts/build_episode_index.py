"""Index the completed BeliefMapNav HM3Dv1 records using read-only baseline assets.

Runtime episode IDs are assigned per content file in Habitat ObjectNavDatasetV1.
The seeded scene shuffle precedes split slicing. Recover the actual scene offsets
from named failures and independently corroborate successes using start headings.
Only audit_ok=true snapshots should feed a population analysis. Python >=3.8.
"""

import argparse
import ast
import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


RATE = re.compile(r"Success rate: (\d+(?:\.\d+)?)% \((\d+) out of (\d+)\)")
FAILED = re.compile(r"Episode (\S+) in scene (\S+) failed due to '([^']+)'\.")
STEP = re.compile(r"Step: (\d+) \| Mode: (.*?) \| Action: (.+)")
BASE = Path('/home/zyq/BeliefMapNav-repro/c9800d0')
OUTPUTS = BASE / 'outputs'
MAIN = OUTPUTS / 'hm3dv1_full_threeworker_dino_qwen35_novideo_resume_idx9_vqa_parser_20261109'
EARLY = OUTPUTS / 'hm3dv1_full_single_gpu2_dino_qwen35_novideo_20261109/shards/0000_0200/attempt_001'
MANIFEST = OUTPUTS / 'hm3dv1_original_failure_videos_20261130.29Dbu5/manifest.jsonl'
DATASET = BASE / 'data/datasets/objectnav/hm3d/v1/val/val.json.gz'
PRE_PARSER_POLICY = '46b91989a08ad81f91d60759dde3a3ce5b45ca2755ad734cef546df0ff9738b5'
EARLY_AV_NAV = '542abd95e3940814e162d8a0deebae3514e254ef'


def jdump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def text_kv(path):
    if not path.is_file():
        return {}
    return dict(line.split('=', 1) for line in path.read_text().splitlines() if '=' in line)


def heading(rotation):
    # Habitat HeadingSensor rotates (0,0,-1) with inverse world quaternion.
    x, y, z, w = rotation
    return math.atan2(2 * (w * y - x * z), w*w + z*z - x*x - y*y)


def close_yaw(a, b):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b))) < 1e-5


def dataset_rows(root):
    paths = [root, *sorted((root.parent / 'content').glob('*.json.gz'))]
    scenes = {}
    hashes = {}
    for path in paths:
        hashes[str(path)] = checksum(path)
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            payload = json.load(stream)
        for local_id, ep in enumerate(payload['episodes']):
            scene = Path(ep['scene_id']).name.split('.')[0]
            members = scenes.setdefault(scene, [])
            if len(members) != local_id:
                raise ValueError(f'Ambiguous runtime episode numbering in {path}, {scene} row {local_id}')
            category = ep.get('object_category') or ep['goals'][0]['object_category']
            members.append(dict(scene_id=scene, episode_id=str(local_id), raw_episode_id=str(ep['episode_id']),
                                dataset_scene_path=ep['scene_id'], dataset_file=str(path), target_category=category,
                                dataset_row_sha256=hashlib.sha256(jdump(ep).encode()).hexdigest(),
                                start_position_json=jdump(ep['start_position']), start_rotation_json=jdump(ep['start_rotation']),
                                initial_geodesic_distance=(ep.get('info') or {}).get('geodesic_distance', ''),
                                expected_yaw=heading(ep['start_rotation'])))
    return scenes, hashes


def results(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    records = []
    num_success = 0
    for index in range(0, len(lines), 3):
        batch = lines[index:index+3]
        if len(batch) != 3 or not RATE.fullmatch(batch[0]) or not batch[1].startswith('failure reason: ') or not batch[2].startswith('episode stats: '):
            raise ValueError(f'Unrecognized/incomplete final triplet {path}:{index+1}')
        metrics = ast.literal_eval(batch[2].split(':', 1)[1].strip())
        reason = batch[1].split(':', 1)[1].strip()
        success = metrics['success']
        if success not in (0, 1) or (reason == 'did_not_fail') != bool(success):
            raise ValueError(f'Outcome inconsistency {path}:{index+1}')
        num_success += int(success)
        ordinal = len(records) + 1
        percent, numerator, denominator = RATE.fullmatch(batch[0]).groups()
        if (int(numerator), int(denominator)) != (num_success, ordinal) or float(percent) != float(f'{num_success / ordinal * 100:.2f}'):
            raise ValueError(f'Cumulative rate discontinuity {path}:{index+1}')
        records.append(dict(success=int(success), failure_reason=reason, metrics=metrics,
                            result_start_line=index+1, run_ordinal=ordinal))
    return records


def stdout_records(path):
    records, splits = [], defaultdict(list)
    first_step, actions, first_step_line, irregular, last_number = None, 0, None, False, None
    boundary = 1
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for lineno, raw in enumerate(stream, 1):
            digest.update(raw)
            line = raw.decode('utf-8', errors='replace').strip()
            if line.startswith(('start_split:', 'end_split:', 'last_episodes:')):
                name, value = line.split(':', 1)
                splits[name].append(int(value.strip()))
            elif line.startswith('Step:'):
                m = STEP.fullmatch(line)
                if not m:
                    raise ValueError(f'Malformed policy step at {path}:{lineno}')
                number = int(m[1])
                if first_step is None:
                    first_step, first_step_line = number, lineno
                irregular |= number != actions
                actions += 1
                last_number = number
            elif line.startswith('episode_stats:'):
                records.append(dict(metrics=ast.literal_eval(line.split(':', 1)[1].strip()),
                                    stdout_start_line=boundary, stdout_first_step_line=first_step_line,
                                    stdout_stats_line=lineno, stdout_end_line=lineno, action_print_count=actions,
                                    policy_steps_contiguous=bool(actions and not irregular), last_policy_step=last_number,
                                    failure_id=None, rate=None))
                first_step, actions, first_step_line, irregular, last_number = None, 0, None, False, None
                boundary = lineno+1
            elif RATE.fullmatch(line) and records:
                records[-1]['rate'] = tuple(map(int, RATE.fullmatch(line).groups()[1:]))
                records[-1]['stdout_end_line'] = lineno
                boundary = lineno+1
            elif FAILED.fullmatch(line):
                if not records or records[-1]['failure_id'] or actions:
                    raise ValueError(f'Unassociated or duplicate failure identity at {path}:{lineno}')
                ident, scene, cause = FAILED.fullmatch(line).groups()
                records[-1].update(failure_id=(scene, ident, cause), stdout_end_line=lineno)
                boundary = lineno+1
    return records, dict(splits), actions, digest.hexdigest()


def identify(rows, scenes):
    """Anchor scene intervals to named failures or a globally unique measured heading."""
    offsets = defaultdict(set)
    all_episodes = [ep for seq in scenes.values() for ep in seq]
    issues = []
    for row in rows:
        anchor = row['failure_id']
        if anchor:
            scene, local_id, cause = anchor
            if cause != row['failure_reason'] or not local_id.isdigit() or scene not in scenes or int(local_id) >= len(scenes[scene]):
                issues.append(f"Failure anchor conflict {row['stdout_path']}:{row['stdout_end_line']}")
                continue
            offsets[scene].add(row['global_index'] - int(local_id))
        else:
            yaw = row['metrics'].get('start_yaw')
            if yaw is None:
                continue
            matches = [ep for ep in all_episodes if close_yaw(yaw, ep['expected_yaw'])]
            if len(matches) == 1:
                ep = matches[0]
                offsets[ep['scene_id']].add(row['global_index'] - int(ep['episode_id']))
    slots = {}
    for scene, members in scenes.items():
        if len(offsets[scene]) != 1:
            issues.append(f'Scene offset ambiguous: {scene}, {sorted(offsets[scene])}')
            continue
        offset = next(iter(offsets[scene]))
        for i, ep in enumerate(members, offset):
            if i in slots:
                issues.append(f'Overlapping scene offsets at split index {i}')
            slots[i] = ep
    for row in rows:
        ep = slots.get(row['global_index'])
        anchor = row['failure_id']
        yaw = row['metrics'].get('start_yaw')
        if ep is None or yaw is None or not close_yaw(yaw, ep['expected_yaw']):
            issues.append(f"Missing/mismatched starting yaw at global index {row['global_index']}")
            continue
        if anchor and anchor[:2] != (ep['scene_id'], ep['episode_id']):
            issues.append(f"Named failure disagrees with global index {row['global_index']}")
            continue
        row.update(ep, episode_uid=ep['scene_id']+':'+ep['episode_id'],
                   identity_basis='stdout_failure+dataset_order+start_yaw' if anchor else 'dataset_order+start_yaw')
    return issues, {s:sorted(v) for s,v in offsets.items()}


def load_attempt(attempt, group, audit):
    final = attempt/'final_result.txt'
    provenance = attempt/'provenance.txt'
    log = attempt/'stdout.log'
    info = text_kv(provenance)
    suite = attempt.parent.parent.parent
    suite_file = suite/'suite_manifest.txt'
    suite_info = text_kv(suite_file)
    source_metadata = dict(worker=info.get('worker','unknown'), physical_gpu=info.get('physical_gpu','unknown'),
                           policy_python=info.get('beliefmap_python','unknown'), qwen_model=info.get('qwen_model','unknown'),
                           qwen_snapshot_recorded=suite_info.get('qwen_snapshot','unknown'),
                           suite_av_nav_commit_recorded=suite_info.get('av_nav_commit','unknown'),
                           policy_sha256=suite_info.get('policy_sha256','unknown'),
                           policy_sha256_inferred='unknown', policy_sha256_inference_basis='unknown')
    source_metadata['policy_sha256_basis'] = ('suite_manifest' if re.fullmatch(r'[a-fA-F0-9]{64}',source_metadata['policy_sha256'])
                                               else 'unknown')
    av_commit = source_metadata['suite_av_nav_commit_recorded']
    if group=='early' and len(av_commit)>=7 and EARLY_AV_NAV.startswith(av_commit) and info.get('beliefmap_root'):
        backup = Path(info['beliefmap_root'])/'vlfm/policy/base_objectnav_policy.py.pre_vqa_parser_ca97a0e'
        if backup.is_file() and checksum(backup)==PRE_PARSER_POLICY:
            source_metadata.update(policy_sha256_inferred=PRE_PARSER_POLICY,
                                   policy_sha256_inference_basis=f'early suite AV-Nav commit {av_commit}; pre-repair backup {backup}; exact SHA256 matches CRLF file in pinned source archive')
    records = results(final) if final.is_file() else []
    trace, splits, trailing, log_sha = stdout_records(log) if log.exists() else ([], {}, 0, None)
    summary = dict(source_group=group, attempt=str(attempt), records=len(records), stdout_records=len(trace), source_metadata=source_metadata,
                   trailing_uncompleted_action_prints=trailing, stdout_sha256=log_sha, splits=splits,
                   evidence_sha256={str(p):checksum(p) for p in (final, provenance, suite_file) if p.is_file()})
    audit['attempts'].append(summary)
    if len(records) != len(trace):
        raise ValueError(f'Result/stdout count mismatch at {attempt}: {len(records)} vs {len(trace)}')
    folder = attempt/'merge_images'
    listed_dirs = {p.name for p in folder.iterdir() if p.is_dir()} if folder.is_dir() else set()
    expected_dirs = {str(x) for x in range(1,len(records)+1)}
    if expected_dirs-listed_dirs:
        audit['issues'].append(f'Missing image directories {attempt}: {sorted(expected_dirs-listed_dirs)}')
    extras = listed_dirs-expected_dirs
    summary['unmatched_image_dirs'] = sorted(extras)
    summary['trailing_image_dirs'] = []
    for name in sorted(extras):
        extra = folder/name
        n_jpg = sum(p.is_file() and p.suffix=='.jpg' and p.stem.isdigit() for p in extra.iterdir())
        candidate = name==str(len(records)+1) and trailing>0
        summary['trailing_image_dirs'].append(dict(path=str(extra), numeric_jpg_count=n_jpg, recorded_trailing_policy_actions=trailing,
                                                   classification='next_uncompleted_episode' if candidate else 'unresolved_extra_directory'))
        if not candidate:
            audit['issues'].append(f'Unexplained additional image directory {extra}')
    if not records:
        return []
    start, end = int(info['start_split']), int(info['end_split'])
    # Re-entry into the same attempt can append to existing output; requires a new session audit.
    if any(key in splits and splits[key] != [expected] for key, expected in
           [('start_split', start), ('end_split', end), ('last_episodes', 0)]):
        raise ValueError(f'Unverified split or resumed-into-existing attempt {attempt}: {splits}')
    if end-start < len(records):
        raise ValueError(f'Split overrun {attempt}')
    running_success = 0
    for i, (row, entry) in enumerate(zip(records, trace)):
        running_success += row['success']
        if row['metrics'] != entry.pop('metrics') or entry['rate'] != (running_success, i+1) or bool(entry['failure_id']) == bool(row['success']):
            raise ValueError(f'Conflicting stdout/metrics/ID at {attempt}, ordinal {i+1}')
        row.update(entry, **source_metadata, global_index=start+i, source_group=group, source_root=info.get('beliefmap_root','unknown'),
                   suite_manifest_path=str(suite_file) if suite_file.is_file() else '',
                   upstream_commit_recorded=suite_info.get('beliefmap_commit','unknown'), adapter_commit_recorded=suite_info.get('adapter_commit','unknown'),
                   provenance_path=str(provenance), stdout_path=str(log), final_result_path=str(final),
                   image_dir=str(folder/str(i+1)), video_path='', manifest_line='', video_header_frames='',
                   manifest_frame_count='', episode_uid='', identity_basis='unresolved')
    return records


def video_header_frames(path):
    result = subprocess.run(['ffprobe', '-v','error','-select_streams','v:0','-show_entries','stream=nb_frames',
                             '-of','default=noprint_wrappers=1:nokey=1',str(path)], capture_output=True, text=True, check=True)
    return int(result.stdout.strip())


def check_media(rows, manifest, audit, probe):
    group = defaultdict(list)
    videos = []
    for n, line in enumerate(manifest.read_text(encoding='utf-8').splitlines(),1):
        m = json.loads(line)
        path = (manifest.parent/m['video']).resolve()
        if manifest.parent.resolve() not in path.parents:
            raise ValueError(f'Manifest video escapes source tree at line {n}')
        group[(m['scene'],str(m['episode_id']))].append((n,m,path))
        videos.append(path)
    by_file = Counter(videos)
    on_disk = {p.resolve() for p in manifest.parent.rglob('*.mp4')}
    audit['video_inventory'] = dict(rows=len(videos), unique_ids=len(group), unique_video_paths=len(by_file),
                                   disk_mp4=len(on_disk), read_header=probe, manifest_sha256=checksum(manifest),
                                   extra_paths=sorted(map(str,on_disk-set(by_file))), missing_paths=sorted(map(str,set(by_file)-on_disk)))
    if len(group)!=len(videos) or len(by_file)!=len(videos) or on_disk!=set(by_file):
        audit['issues'].append('Manifest identity/path multiplicity or disk inventory differs; see video_inventory')
    matched = set()
    for row in rows:
        image_dir = Path(row['image_dir'])
        image_ids = []
        zero_size = []
        if image_dir.is_dir():
            with os.scandir(image_dir) as entries:
                for ent in entries:
                    if ent.name.endswith('.jpg') and ent.name[:-4].isdigit() and ent.is_file():
                        image_ids.append(int(ent.name[:-4]))
                        if ent.stat().st_size==0:
                            zero_size.append(ent.name)
        row['image_frame_count'] = len(image_ids)
        row['zero_byte_jpg_count'] = len(zero_size)
        row['image_contiguous_from_zero'] = bool(image_ids and sorted(image_ids)==list(range(len(image_ids))))
        if zero_size:
            audit['issues'].append(f'{len(zero_size)} zero-byte JPGs in {image_dir}; first five: {sorted(zero_size)[:5]}')
        row['image_mapping_basis'] = 'unresolved'
        aligned = (row['image_contiguous_from_zero'] and not zero_size and len(image_ids)==row['action_print_count']
                   and row['policy_steps_contiguous'] and row['identity_basis']!='unresolved')
        if aligned:
            row['image_mapping_basis'] = 'fresh_attempt_reset_order+ordered_outcome_and_yaw+continuous_frame_numbers_and_policy_count'
        else:
            audit['issues'].append(f'Unresolved image/record correspondence at {image_dir}')
        if not row['image_contiguous_from_zero']:
            audit['issues'].append(f'Empty or noncontiguous debug frame numbers {image_dir}')
        key = (row.get('scene_id'), row.get('episode_id'))
        hits = group.get(key, [])
        if row['success']:
            if hits:
                audit['issues'].append(f'Success unexpectedly has failure video {key}')
            continue
        if len(hits) != 1:
            audit['issues'].append(f'Failure has {len(hits)} manifest rows {key}')
            continue
        n, media, path = hits[0]
        matched.add(key)
        if (Path(media['source']).resolve()!=image_dir.resolve() or media['failure_reason']!=row['failure_reason']
                or media['frame_count']!=len(image_ids) or not path.is_file() or path.stat().st_size==0):
            audit['issues'].append(f'Failure video/image evidence disagreement at manifest line {n}')
            continue
        row.update(video_path=str(path), manifest_line=n, manifest_frame_count=media['frame_count'])
        if aligned:
            row['image_mapping_basis'] += '+named_failure_manifest_source_path'
        if probe:
            try:
                row['video_header_frames'] = video_header_frames(path)
                if row['video_header_frames']!=media['frame_count']:
                    audit['issues'].append(f'MP4 header frame mismatch line {n}')
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                audit['issues'].append(f'MP4 header unavailable line {n}: {exc}')
    if set(group) != matched:
        audit['issues'].append(f'{len(set(group)-matched)} unused manifest identities')


def write_rows(path, rows, fields):
    with path.open('x',encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--main',type=Path,default=MAIN)
    p.add_argument('--early',type=Path,default=EARLY)
    p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--manifest',type=Path,default=MANIFEST)
    p.add_argument('--probe-video-headers',action='store_true',help='Verify MP4 nb_frames via ffprobe; does not perform full decoding.')
    p.add_argument('--out',required=True,type=Path,help='New, unused directory')
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    audit = dict(attempts=[],issues=[],audit_ok=False, arguments={k:str(v) for k,v in vars(args).items()})
    try:
        scenes, audit['dataset_sha256'] = dataset_rows(args.dataset)
        rows = []
        baseline_attempts = sorted(args.main.glob('**/shards/*/attempt_001'))
        if not args.early.is_dir() or not baseline_attempts:
            raise ValueError('Missing main/early inputs')
        for group, attempt in [('early',args.early)]+[('main',a) for a in baseline_attempts]:
            rows.extend(load_attempt(attempt, group, audit))
        rows.sort(key=lambda r:r['global_index'])
        errors, audit['observed_scene_offsets'] = identify(rows, scenes)
        audit['issues'].extend(errors)
        n_dataset = sum(map(len,scenes.values()))
        if [r['global_index'] for r in rows] != list(range(n_dataset)):
            audit['issues'].append('Completed records do not cover the dataset global indices exactly once')
        check_media(rows, args.manifest,audit,args.probe_video_headers)
        successes = sum(r['success'] for r in rows)
        groups = Counter(r['source_group'] for r in rows)
        verified_uids = [r['episode_uid'] for r in rows if r['episode_uid']]
        audit['counts'] = dict(completed=len(rows),dataset=n_dataset,source_groups=dict(groups),
                               unique_uids=len(set(verified_uids)), unresolved=len(rows)-len(verified_uids),
                               success=successes,failed=len(rows)-successes,
                               zero_byte_jpgs=sum(r['zero_byte_jpg_count'] for r in rows),
                               failure_reasons=dict(Counter(r['failure_reason'] for r in rows)),
                               image_count_disagrees_with_logged_actions=sum(r['image_frame_count']!=r['action_print_count'] for r in rows),
                               noncontiguous_policy_steps=sum(not r['policy_steps_contiguous'] for r in rows))
        if (groups['early'],groups['main'],len(verified_uids),len(set(verified_uids)),successes,len(rows)-successes)!=(9,1991,2000,2000,1290,710):
            audit['issues'].append('Observed source/outcome/identity counts differ from the supplied baseline totals')
        for row in rows:
            row['metrics_json'] = jdump(row.pop('metrics'))
            row.pop('rate'); row.pop('failure_id')
        fields = sorted(set().union(*(r.keys() for r in rows)))
        for name, selected in [('episode_master_index',rows),('successful_episode_index',[r for r in rows if r['success']]),
                               ('failed_episode_index',[r for r in rows if not r['success']])]:
            write_rows(args.out/(name+'.csv'),selected,fields)
        audit['audit_ok'] = not audit['issues']
    except (OSError, ValueError, TypeError, KeyError, IndexError, SyntaxError) as exc:
        audit['issues'].append(f'{type(exc).__name__}: {exc}')
    (args.out/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:audit.get(k) for k in ('audit_ok','counts')},ensure_ascii=False))
    for issue in audit['issues'][:10]:
        print(issue,file=sys.stderr)
    return 0 if audit['audit_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
