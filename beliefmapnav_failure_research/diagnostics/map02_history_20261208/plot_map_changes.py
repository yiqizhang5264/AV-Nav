"""Show archived map panels at a switch and the nearest earlier green-path match."""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def panel(path):
    with Image.open(path) as im:
        if im.size not in ((7733, 1000), (2333, 1000)):
            raise ValueError(f'Unexpected archive dimensions: {path}')
        # A fixed, identical map window preserves spatial comparisons across episodes.
        return im.crop((1333 + 240, 200, 1333 + 760, 720)).resize((304, 304), Image.Resampling.LANCZOS)


def main(index, matches, out, font):
    with index.open() as f:
        rows = {r['episode_uid']: r for r in csv.DictReader(f)}
    sheet = Image.new('RGB', (1284, 844), '#fbfaf8')
    draw = ImageDraw.Draw(sheet)
    title = ImageFont.truetype(str(font), 25)
    caption = ImageFont.truetype(str(font), 18)
    small = ImageFont.truetype(str(font), 16)
    draw.text((16, 9), '图02的楼层切换与历史绿线', font=title, fill='#172624')
    draw.text((16, 46), '四列使用原始障碍与探索地图的同一裁剪窗口和比例。亮绿为轨迹，浅绿为已探索区域。', font=caption, fill='#34453f')
    for row, uid in enumerate(('qyAac8rV8Zk:90', 'DYehNKdT76V:26')):
        data=json.loads((matches / (uid.replace(':','_')+'.json')).read_text())
        old=next(m for m in data['matches'] if m['worker_of']==uid)
        t=data['fork_t']; directory=Path(rows[uid]['image_dir'])
        entries=[('切层前',directory/f'{t-1}.jpg'),('切层当步',directory/f'{t}.jpg'),
                 ('切层后一步',directory/f'{t+1}.jpg'),('同一 worker 的早先一集',Path(old['path']))]
        y=87+378*row
        for col,(label,path) in enumerate(entries):
            x=14+320*col
            draw.text((x,y),label,font=caption,fill='#172624')
            case=uid if col<3 else old['uid']
            draw.text((x,y+27),f"{case}  t{path.stem}",font=small,fill='#34453f')
            sheet.paste(panel(path), (x,y+54))
    with out.open('xb') as f:
        sheet.save(f,format='PNG',optimize=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('index','matches','out','font'):
        p.add_argument(name,type=Path)
    a=p.parse_args();main(a.index,a.matches,a.out,a.font)
