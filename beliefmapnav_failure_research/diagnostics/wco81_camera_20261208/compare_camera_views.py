"""Link original pre-action camera panels to logged tilt commands for a failed case and its control."""
import argparse
import csv
import hashlib
from itertools import groupby, islice
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont


PANEL_STEPS = {'wcojb4TFT35:81': (28, 29, 37, 244, 245, 246, 300, 499), 'wcojb4TFT35:73': (406,)}
ACTION = re.compile(r'Step:\s*(\d+)\s*\|\s*Mode:\s*(\w+)\s*\|\s*Action:\s*(\d+)')
LABELS = {0: 'STOP', 1: '前进', 2: '左转', 3: '右转', 4: '抬头', 5: '低头'}


def episode(row, tilt):
    first = int(row['stdout_start_line'])
    end = int(row['stdout_stats_line'])
    pitch = 0
    steps = []
    with Path(row['stdout_path']).open() as stream:
        for number, line in enumerate(islice(stream, first - 1, end), start=first):
            match = ACTION.search(line)
            if not match:
                continue
            step, mode, action = int(match[1]), match[2], int(match[3])
            if step != len(steps) or action not in LABELS:
                raise ValueError('Unexpected action or discontinuous episode')
            steps.append(dict(t=step, mode=mode, action=action, pre_pitch=pitch, line=number))
            pitch += {4: tilt, 5: -tilt}.get(action, 0)
    if len(steps) != int(row['action_print_count']):
        raise ValueError('Incomplete episode')
    intervals = []
    for mode, records in groupby(steps, key=lambda s: s['mode']):
        group = list(records)
        intervals.append([mode, group[0]['t'], group[-1]['t']])
    return dict(uid=row['episode_uid'], stdout=row['stdout_path'], jpg_dir=row['image_dir'],
                metrics=json.loads(row['metrics_json']), intervals=intervals, steps=steps)


def make_figure(records, out, font_file):
    font = ImageFont.truetype(str(font_file), 19)
    large = ImageFont.truetype(str(font_file), 23)
    sheet = Image.new('RGB', (1080, 1015), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 5), 'wcojb4TFT35　原始 RGB 与动作前相机仰角', font=large, fill='black')
    draw.text((10, 39), '每格为执行所标动作之前的观测。转动机身只改变航向；最后一格为同场景成功对照。', font=font, fill='#34414a')
    cell = 0
    for uid, times in PANEL_STEPS.items():
        case = records[uid]
        for t in times:
            entry = case['steps'][t]
            path = Path(case['jpg_dir']) / f'{t}.jpg'
            with Image.open(path) as raw:
                if raw.height != 1000 or raw.width < 2333:
                    raise ValueError(f'Unexpected panel shape at {path}')
                rgb = raw.crop((0, 0, 1333, 1000)).resize((344, 258), Image.Resampling.LANCZOS)
            x = 9 + cell % 3 * 360
            y = 83 + cell // 3 * 309
            draw.text((x, y), f"{uid.split(':')[1]} 集  t{t}   {entry['pre_pitch']:+d}°   本步{LABELS[entry['action']]}",
                      fill='black', font=font)
            sheet.paste(rgb, (x, y + 31))
            entry['archived_jpeg_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            cell += 1
    with out.open('xb') as stream:
        sheet.save(stream, format='JPEG', quality=91, optimize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('chinese_font', type=Path)
    parser.add_argument('--tilt', type=int, required=True, help='Look angle from the deployed Habitat action config (degrees)')
    args = parser.parse_args()
    with args.index.open(encoding='utf-8-sig') as stream:
        records = {r['episode_uid']: episode(r, args.tilt) for r in csv.DictReader(stream) if r['episode_uid'] in PANEL_STEPS}
    if set(records) != set(PANEL_STEPS):
        raise ValueError('Failed to locate both cases')
    args.output.mkdir(parents=True, exist_ok=False)
    make_figure(records, args.output / 'camera_sequence.jpg', args.chinese_font)
    with (args.output / 'comparison.json').open('x') as stream:
        json.dump(records, stream, ensure_ascii=False, indent=2)
