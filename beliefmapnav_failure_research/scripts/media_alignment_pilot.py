"""Check sampled JPG/MP4 alignment in the fixed matched pilot. Emit numbers only."""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version


RESAMPLING = getattr(Image, 'Resampling', Image).LANCZOS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decode_selected(path, ordinals, ffmpeg, ffprobe):
    meta = subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0','-show_entries',
                                    'stream=width,height,nb_frames','-of','json',str(path)])
    stream = json.loads(meta)['streams'][0]
    width, height = stream['width'], stream['height']
    query = '+'.join('eq(n\\,%d)' % n for n in ordinals)
    # Sequential decode from frame zero, in presentation order, without seeking or FPS resampling.
    raw = subprocess.check_output([ffmpeg,'-nostdin','-v','error','-xerror','-threads','1','-i',str(path),
                                   '-map','0:v:0','-an','-vf','select='+query,'-vsync','0',
                                   '-threads','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    length = width*height*3
    if len(raw) != len(ordinals)*length:
        raise ValueError(f'Decoded {len(raw)} bytes; expected {len(ordinals)*length}')
    return {n:Image.frombytes('RGB',(width,height),raw[i*length:(i+1)*length]) for i,n in enumerate(ordinals)}, int(stream['nb_frames'])


def geometry(source, canvas, mode):
    """Three prespecified geometries. Scores are never minimized across modes."""
    w, h = canvas
    if mode == 'stretch':
        return (0,0,w,h)
    scale = min(w/source.width, h/source.height)
    iw, ih = max(1,round(source.width*scale)), max(1,round(source.height*scale))
    x, y = ((w-iw)//2,(h-ih)//2) if mode == 'fit_center' else (0,0)
    return (x,y,x+iw,y+ih)


def compare(source, video, mode):
    x0,y0,x1,y1 = geometry(source,video.size,mode)
    target = source.resize((x1-x0,y1-y0),RESAMPLING)
    delta = (np.asarray(target,dtype=np.float32)-np.asarray(video.crop((x0,y0,x1,y1)),dtype=np.float32))
    # Left RGB panel is 4:3 in the original composer. Limit to visible content width.
    rgb_width = max(1, min(target.width, round(min(source.width, source.height*4/3)*target.width/source.width)))
    full_abs = np.abs(delta)
    mse = float(np.mean(delta*delta))
    video_arr = np.asarray(video,dtype=np.float32)
    pad_channels = (video.width*video.height - target.width*target.height)*3
    pad_sum = float(np.sum(video_arr,dtype=np.float64) - np.sum(video_arr[y0:y1,x0:x1],dtype=np.float64))
    return dict(rect=[x0,y0,x1,y1],content_mae=float(np.mean(full_abs)), rgb_panel_mae=float(np.mean(full_abs[:,:rgb_width])),
                content_psnr_db=10*math.log10(255**2/mse) if mse else None, perfect_content=not mse,
                pad_mae_to_black=pad_sum/pad_channels if pad_channels else None)


def episode(row, role, case_uid, args):
    folder = Path(row['image_dir'])
    count = int(row['image_frame_count'])
    files = sorted(int(p.stem) for p in folder.iterdir() if p.is_file() and p.suffix=='.jpg' and p.stem.isdecimal())
    if not files or files != list(range(count)) or count != int(row['action_print_count']):
        raise ValueError(f'Image ordinals or total policy-action print count inconsistent for {folder}')
    selected = sorted({0,(count-1)//2,count-1})
    samples, sources = [], {}
    for n in selected:
        path = folder/(str(n)+'.jpg')
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as source:
            if source.format != 'JPEG':
                raise ValueError(f'Unexpected image format {source.format} at {path}')
            source.load()
            sources[n] = source.convert('RGB')
            samples.append(dict(ordinal=n, image_path=str(path), jpg_width=source.width, jpg_height=source.height,
                                jpg_bytes=len(data), jpg_sha256=sha(data)))
    result = dict(episode_uid=row['episode_uid'],role=role,case_uid=case_uid,image_dir=str(folder),
                  image_count=count, consecutive_ordinals=True, action_print_count=int(row['action_print_count']),samples=samples)
    if int(row['success']):
        return result
    path = Path(row['video_path'])
    movie, n_header = decode_selected(path,selected,args.ffmpeg,args.ffprobe)
    if n_header != count:
        raise ValueError(f'MP4 header count {n_header} disagrees with {count} at {path}')
    result.update(video_path=str(path), video_width=movie[selected[0]].width, video_height=movie[selected[0]].height,
                  header_frames=n_header)
    for sample in samples:
        n = sample['ordinal']
        sample['same_ordinal'] = {mode:compare(sources[n],movie[n],mode) for mode in ('fit_top_left','fit_center','stretch')}
        # Preserve all within-video negative controls. Visually identical revisits may tie.
        sample['other_ordinals_fit_top_left'] = {str(other):compare(sources[n],movie[other],'fit_top_left')
                                               for other in selected if other!=n}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('index',type=Path)
    p.add_argument('matches',type=Path,help='matches.jsonl written by paired_pilot.py')
    p.add_argument('out',type=Path,help='new directory for numeric summaries')
    p.add_argument('--ffmpeg',default='ffmpeg')
    p.add_argument('--ffprobe',default='ffprobe')
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    with a.index.open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_uid = {r['episode_uid']:r for r in rows}
    if len(rows)!=len(by_uid) or '' in by_uid:
        raise ValueError('Incomplete or nonunique index')
    matches = [json.loads(line) for line in a.matches.read_text(encoding='utf-8').splitlines()]
    summaries, issues = [], []
    for match in matches:
        for field,role,expected in [('case_uid','failure',0),('control_uid','success',1)]:
            uid = match[field]
            if uid is None:
                continue
            try:
                row = by_uid[uid]
                if int(row['success'])!=expected or row['identity_basis'] in ('','unresolved'):
                    raise ValueError('Role or identity mismatch')
                summaries.append(episode(row,role,match['case_uid'],a))
            except (OSError,KeyError,ValueError,subprocess.CalledProcessError) as exc:
                issues.append(dict(episode_uid=uid,error=str(exc)))
    with (a.out/'media_alignment.jsonl').open('x',encoding='utf-8') as f:
        for summary in summaries:
            f.write(json.dumps(summary,ensure_ascii=False,allow_nan=False)+'\n')
    pilot = [s for ep in summaries if ep['role']=='failure' for s in ep['samples']]
    errors = [s['same_ordinal']['fit_top_left']['rgb_panel_mae'] for s in pilot]
    distinct = [s for s in pilot if s['other_ordinals_fit_top_left']]
    better = sum(s['same_ordinal']['fit_top_left']['rgb_panel_mae'] < min(x['rgb_panel_mae'] for x in s['other_ordinals_fit_top_left'].values()) for s in distinct)
    meta = dict(pairs_requested=len(matches), completed_success_episodes=sum(ep['role']=='success' for ep in summaries),
                completed_failure_episodes=sum(ep['role']=='failure' for ep in summaries),
                success_jpg_decoded=sum(len(ep['samples']) for ep in summaries if ep['role']=='success'),
                failure_frames_compared=len(pilot), same_ordinal_rgb_mae_lower_than_both_other_ordinals=better,
                comparisons_with_other_ordinals=len(distinct), rgb_mae_min_median_max=[min(errors),float(np.median(errors)),max(errors)] if errors else None,
                prespecified_primary_geometry='aspect fit, round size, top-left, black padding; original JPEG RGB, Lanczos resize',
                scale='MAE in RGB levels from 0 to 255; compare rows across three prespecified geometries',
                ordinal_rule='first, floor((N-1)/2), last; 0-based JPG number and video presentation ordinal',
                success_evidence='directory ordinals, policy count, three original JPGs fully decoded; success has no MP4 reference',
                input_sha256={str(path):sha(path.read_bytes()) for path in (a.index,a.matches)},
                ffmpeg=subprocess.check_output([a.ffmpeg,'-version'],text=True).splitlines()[0],
                ffprobe=subprocess.check_output([a.ffprobe,'-version'],text=True).splitlines()[0],
                pillow=pillow_version,numpy=np.__version__,issues=issues)
    (a.out/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False))
    return int(bool(issues))


if __name__ == '__main__':
    sys.exit(main())
