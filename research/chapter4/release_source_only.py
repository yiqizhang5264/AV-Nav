"""Release only source-view verification from an otherwise sealed camera-endpoint archive."""
import argparse
import json
from pathlib import Path
import time

from masked_view_updates import digest,dump,require


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path);p.add_argument("model_sha256")
    p.add_argument("--wait",action="store_true")
    a=p.parse_args()
    require(len(a.model_sha256)==64 and all(x in "0123456789abcdef" for x in a.model_sha256),"invalid model lock")
    if a.wait:
        while not (a.archive/"sealed.json").is_file():time.sleep(10)
    seal=json.loads((a.archive/"sealed.json").read_bytes())
    panel=json.loads((a.archive/"frozen_panel.json").read_bytes())
    require(seal["panel_sha256"]==digest((a.archive/"frozen_panel.json").read_bytes()),"unverified request panel")
    rows={}
    for index,entry in enumerate(panel["candidate_records"]):
        if entry["arm"]!="stay":continue
        view=json.loads((a.archive/"reviews"/f"{index:06d}.json").read_bytes())
        require(view["row_sha256"]==entry["row_sha256"] and view["arm"]=="stay" and view["box_index"]==0
                and view["achieved"] and view["score"]>=.8 and view["seed"]==173,"source record mismatch")
        verdict=(view["parsed"] if view["status"]=="reviewed" and view["parse_ok"] else "invalid")
        require(verdict in ("yes","no","invalid") and view["row_sha256"] not in rows,"duplicate/bad source")
        rows[view["row_sha256"]]=verdict
    a.out.mkdir(parents=True,exist_ok=False)
    dump(a.out/"stay_verdicts.json",rows)
    dump(a.out/"identity.json",dict(model_sha256=a.model_sha256,only="reached stay top detection score >=.80",
         rows=len(rows),seed=173,original_sources=seal["n_sources"],source_protocol_sha256=panel["source_protocol_sha256"],
         source_view_file_sha256=digest((a.out/"stay_verdicts.json").read_bytes())))
    print("released source-only map with fixed model identity")


if __name__=="__main__":main()
