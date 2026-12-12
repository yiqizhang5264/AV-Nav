"""Make a 2x2 evidentiary plate from the native debug RGB panels of the first certified pair."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_steps(folder):
    rows, pending = [], []
    regex = re.compile(r"Step:\s*(\d+)\s*\|\s*Mode:\s*([^|]+?)\s*\|\s*Action:\s*(\d+)")
    for n, text in enumerate((folder/"worker.log").read_text(encoding="utf-8",errors="replace").splitlines(),1):
        match = regex.fullmatch(text.strip())
        if match:
            if int(match[1]) != len(rows):
                raise ValueError("Native steps are not contiguous")
            rows.append(dict(mode=match[2], action=int(match[3]), log_line=n, lines=pending))
            pending=[]
        else:
            pending.append((n,text))
    return rows


def font(path, size):
    for index in range(10):
        try:
            face=ImageFont.truetype(str(path),size,index=index)
        except OSError:
            break
        if "CJK SC" in face.getname()[0]:
            return face
    return ImageFont.truetype(str(path),size)


def dashed_box(draw, xy, ink):
    x1,y1,x2,y2=xy
    for x in range(x1,x2,12):
        for y in (y1,y2):
            draw.line((x,y,min(x+7,x2),y),fill=ink,width=3)
    for y in range(y1,y2,12):
        for x in (x1,x2):
            draw.line((x,y,x,min(y+7,y2)),fill=ink,width=3)


def run(args):
    study=args.study
    pair_path=study/"000/comparison.json"
    physical_path=args.followthrough/"000.json"
    pair,physical=read(pair_path),read(physical_path)
    if (pair["status"]!="bound" or pair["uid"]!="hm3dv1/train/6imZUJGRUq4/36468"
            or physical["comparison_sha"]!=digest(pair_path)
            or pair["prefix"]["diverging_actions"]!=[1,3] or not pair["prefix"]["predecision_inputs_equal"]):
        raise ValueError("Pair or physical observations do not match the illustrated contrast")
    first=pair["first_changed_step"]
    if first!=14:
        raise ValueError("Unexpected first changed step")
    landmark=first+2
    infos={}
    for role in ("control","candidate"):
        rec_path=Path(pair[role])
        if digest(rec_path)!=pair[role+"_sha"]:
            raise ValueError("Arm record changed")
        folder=Path(read(rec_path)["record"])
        rec=read(rec_path)
        steps=native_steps(folder)
        prefix=[json.loads(z) for z in (folder/"prefix.jsonl").read_text().splitlines()]
        if len(steps)!=len(prefix) or any(s["action"]!=p["action"] for s,p in zip(steps,prefix)):
            raise ValueError("Native mode/action trace disagrees with returned trajectory")
        first_nav=next(t for t,s in enumerate(steps) if s["mode"]=="navigate")
        logs=steps[first_nav]["lines"]
        affirmative=[i for i,l in logs if re.fullmatch(r"Answer:\s*yes\.?",l.strip(),re.I)]
        writes=[i for i,l in logs if l.strip()=="update the object map"]
        available=[i for i,l in logs if re.fullmatch(r"have the target object\?\s*True",l.strip())]
        distances=[float(l.split(":")[-1]) for _,l in logs if "cur_dis_to_goal:" in l]
        if not affirmative or not writes or not available or len(distances)!=1:
            raise ValueError("Missing native confirmation or waypoint")
        gt=physical["arms"][role]["offline_replay"]["frames"][str(landmark)]
        fh=physical["arms"][role]
        if not (gt["rgb_bound"] and gt["depth_bound"] and fh["offline_replay"]["complete_legal_inventory"]
                and fh["files"]["record.json"]==digest(rec_path)):
            raise ValueError("Unbound physical camera or incomplete legal inventory")
        paths={t:folder/"merge_images/1"/f"{t}.jpg" for t in (landmark,first_nav)}
        if {int(x.stem) for x in (folder/"merge_images/1").glob("*.jpg")}!=set(range(len(prefix))):
            raise ValueError("Incomplete native montage sequence")
        if any(Image.open(p).size!=(7733,1000) for p in paths.values()):
            raise ValueError("Deployed montage dimensions differ")
        infos[role]=dict(record=str(rec_path),record_sha=digest(rec_path),native_log=str(folder/"worker.log"),
            native_log_sha=digest(folder/"worker.log"),terminal_success=rec["success"],spl=rec["spl"],
            camera_rect=[0,0,1333,1000],native_rgb_size=[640,480],first_navigate_t=first_nav,
            waypoint_xy_distance=distances[0],qwen_yes_line=affirmative[0],map_write_line=writes[0],
            has_target_line=available[0],elapsed_actions_from_divergence_to_navigate=first_nav-first,
            t16=gt,frames={str(t):dict(source=str(path),sha=digest(path),mode=steps[t]["mode"],
            mode_log_line=steps[t]["log_line"],native_rgb_tensor_sha=prefix[t]["pre"]["rgb"],
            native_depth_tensor_sha=prefix[t]["pre"]["depth"]) for t,path in paths.items()})
    if infos["control"]["t16"]["top"] is not None or infos["candidate"]["t16"]["top"] is None:
        raise ValueError("Unexpected t16 source detection roles")

    canvas=Image.new("RGB",(1512,1493),"#ffffff")
    draw=ImageDraw.Draw(canvas)
    ink,muted="#142429","#45585d"
    regular=lambda n:font(args.font,n)
    bold=lambda n:font(args.bold,n)
    draw.text((32,16),"一次回看如何改变找床过程",font=bold(44),fill=ink)
    draw.text((34,81),"6imZUJGRUq4  ·  episode 36468     t14 两臂视野相同，对照前进，回看策略右转 30°。",font=regular(24),fill=muted)
    columns={"control":(34,"原策略（被动对照）"),"candidate":(770,"最近三维表面回看")}
    width,height=708,531
    for role,(x,title) in columns.items():
        item=infos[role]
        draw.text((x,131),title,font=bold(32),fill=ink)
        for t,y in ((landmark,218),(item["first_navigate_t"],854)):
            snapshot=item["frames"][str(t)]
            with Image.open(snapshot["source"]) as im:
                panel=im.crop(item["camera_rect"]).resize((width,height),Image.Resampling.LANCZOS)
            canvas.paste(panel,(x,y))
            if t==landmark:
                draw.text((x,y-40),f"t{t}   探索",font=bold(24),fill=ink)
                gt=item["t16"]
                top=gt["top"]
                if top is None:
                    note="合法床 0 像素，YOLO 无目标框。"
                else:
                    xy=[x+round(top["xyxy"][0]*width/640), y+round(top["xyxy"][1]*height/480),
                        x+round(top["xyxy"][2]*width/640), y+round(top["xyxy"][3]*height/480)]
                    dashed_box(draw,xy,"#00f1f2")
                    note=f"床 492 有 {gt['legal_pixels']['492']:,} 像素，YOLO {top['confidence']:.3f}，掩膜 IoU {top['iou']['492']:.3f}。"
                draw.text((x,y+height+5),note,font=regular(21),fill=ink)
            else:
                draw.text((x,y-40),f"t{t}   首次进入目标导航",font=bold(24),fill=ink)
                draw.text((x,y+height+5),f"Qwen 肯定，写入目标云。内部目标点平面距离 {item['waypoint_xy_distance']:.2f} m。",
                          font=regular(21),fill=ink)
    draw.line((34,1439,1478,1439),fill="#bdc9cb",width=1)
    draw.text((34,1449),"青色虚线为同帧离线 YOLO 框。第二行彩色框和红色轮廓为原生叠加。两行均取原调试图的完整相机区域。",
              font=regular(20),fill=muted)
    args.out.mkdir(parents=True,exist_ok=False)
    name="bed_weak_and_navigation.png"
    canvas.save(args.out/name,optimize=True)
    evidence=dict(uid=pair["uid"],measurement="Existing native montage's first 1333x1000 camera region only; offline t16 YOLO box is the only added image annotation. No simulator or model calls.",pair=str(pair_path),
      pair_sha=digest(pair_path),physical=str(physical_path),physical_sha=digest(physical_path),
      first_different_action=first,actions=pair["prefix"]["diverging_actions"],arms=infos,
      source_layout="Deployed vlfm/policy/itm_policy.py first hconcat panel; native step_num is zero-based. Native overlays include contours and rounded confidence labels.",
      font=str(args.font),bold=str(args.bold),font_sha=digest(args.font),bold_sha=digest(args.bold),
      code_sha=digest(Path(__file__)),figure_sha=digest(args.out/name))
    (args.out/"evidence.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("study","followthrough","out"):
        parser.add_argument(field,type=Path)
    parser.add_argument("--font",type=Path,default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    parser.add_argument("--bold",type=Path,default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"))
    run(parser.parse_args())
