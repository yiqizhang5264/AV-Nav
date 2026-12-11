"""Verify sealed raw Qwen responses with the frozen native parser, without releasing verdicts."""
import argparse
import json
from pathlib import Path
import time

from expanded_reviews import HELPER_SHA,load_helper
from masked_view_updates import digest,dump,require


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("helper",type=Path);p.add_argument("deployment",type=Path)
    a=p.parse_args()
    while not (a.archive/"sealed.json").is_file():time.sleep(5)
    source=load_helper(a.helper,"sealed_native_decision_audit",HELPER_SHA)
    _,parser=source.native(a.deployment)
    n=0;ids=set()
    for f in sorted((a.archive/"reviews").glob("*.json")):
        view=json.loads(f.read_bytes())
        if view["status"]!="reviewed":continue
        key=view["request_sha256"]
        req=json.loads((a.archive/"requests"/(key+".json")).read_bytes())
        try:verdict,ok=parser(req["raw_output"]),True
        except ValueError:verdict,ok="no",False
        require(req["request_sha256"]==key and req["model"]==source.MODEL and
                req["parsed"]==view["parsed"]==verdict and req["parse_ok"]==view["parse_ok"]==ok,
                "raw-to-native decision mismatch")
        n+=1;ids.add(key)
    seal=a.archive/"sealed.json"
    require(len(ids)==json.loads(seal.read_bytes())["unique_requests"],"request count mismatch")
    dump(a.archive/"native_reparse_verified.json",dict(n_records=n,unique_requests=len(ids),seal_sha256=digest(seal.read_bytes()),
         original_parser_sha256=source.POLICY_SHA,native_prompt_module_sha256=source.API_SHA,verdicts_disclosed=False))
    print("verified native parsing in sealed archive")


if __name__=="__main__":main()
