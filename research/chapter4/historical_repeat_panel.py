"""Illustrate two pre-specified recurrent-weak categories using registered historical camera panels."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont


def read(p):return json.loads(p.read_bytes())


def main(a):
    data=read(a.repeat)["rows"];refs={r["uid"]:r for r in read(a.manifest)["entries"]}
    canvas=Image.new("RGB",(1016,857),"white");draw=ImageDraw.Draw(canvas)
    family="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    def font(n):return ImageFont.truetype(family,n)
    draw.text((15,10),"Two different camera centers can reinforce the right or wrong entity",fill="black",font=font(24))
    selection=[]
    for i,role in enumerate(("registered_goal","other_known_entity")):
        ys=55+i*390
        pool=[(x["uid"],z["repeat"]["translated"]["after"],x,z) for x in data for z in x["physical_entities"]
               if z["role"]==role and "translated" in z["repeat"] and not z["repeat"]["translated"]["first_high_ever_before_or_at"]]
        if not pool:
            draw.text((15,ys),"No eligible paired weak detections for "+role,fill="black",font=font(19));continue
        _,_,ep,entity=min(pool,key=lambda q:(q[0],q[1],q[3]["sid"]))
        uid=ep["uid"];sid=entity["sid"];b=entity["repeat"]["translated"]
        trajectory=read(a.run/uid.replace(":","_")/"trajectory.json")
        color="#12bd82" if role=="registered_goal" else "#e5a227"
        draw.text((15,ys),f"{uid} | target {ep['category']} | raw instance {sid}: {entity['raw']} | camera separation {b['center_distance_m']:.2f} m",fill="black",font=font(19))
        show=[]
        for ix,t in enumerate([b["before"],b["after"]]):
            o=trajectory["observations"][str(t)]
            det=max([d for d in o["detections"] if d["source_instances"] and d["source_instances"][0]["id"]==sid and d["source_instances"][0]["count"]*2>d["mask_pixels"]],key=lambda z:z["confidence"])
            f=Path(refs[uid]["image_dir"])/(str(t)+".jpg")
            if hashlib.sha256(f.read_bytes()).hexdigest()!=o["jpeg_sha"]:raise ValueError("Archived frame SHA mismatch")
            raw=Image.open(f).convert("RGB");w=int(raw.height*640/480)
            img=raw.crop((0,0,w,raw.height)).resize((640,480))
            ImageDraw.Draw(img).rectangle(det["xyxy"],outline=color,width=5)
            img=img.resize((443,332),Image.Resampling.LANCZOS);x=15+503*ix
            canvas.paste(img,(x,ys+31))
            purity=det["source_instances"][0]["count"]/det["mask_pixels"]
            draw.text((x,ys+364),f"t{t}   YOLO {det['confidence']:.3f}   mask ownership {purity:.1%}",fill="black",font=font(16))
            show.append(dict(t=t,confidence=det["confidence"],purity=purity,jpeg_sha=o["jpeg_sha"],path=str(f)))
        selection.append(dict(uid=uid,sid=sid,raw=entity["raw"],role=role,frames=show))
    draw.text((15,837),"Illustrations selected by episode ID then frame for each category. Exact simulator IDs are used only for offline attribution.",fill="black",font=font(13))
    with a.output.open("xb") as f:canvas.save(f,"PNG")
    with a.evidence.open("x") as f:json.dump(selection,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","repeat","manifest","output","evidence"):p.add_argument(k,type=Path)
    main(p.parse_args())
