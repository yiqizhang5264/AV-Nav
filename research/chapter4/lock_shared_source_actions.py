"""Bundle preregistered decisions from two independent read-only users of the same source views."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(data):return hashlib.sha256(data).hexdigest()


def checked_rows(path, expected):
    data=path.read_bytes()
    if digest(data)!=expected:raise ValueError("changed signed input "+str(path))
    rows=[json.loads(l) for l in data.splitlines() if l.strip()]
    if len({r["row_sha256"] for r in rows})!=len(rows):raise ValueError("duplicated signed row")
    return {r["row_sha256"]:r for r in rows}


def lock(source, rootpath, rootsha, relaypath, relaysha, out):
    ready=json.loads((source/"ready.json").read_bytes())
    records=checked_rows(source/"sources.jsonl",ready["sources_sha256"])
    decisions=[checked_rows(rootpath,rootsha),checked_rows(relaypath,relaysha)]
    if len(records)!=ready["n"] or any(set(t)!=set(records) for t in decisions):raise ValueError("incomplete joined sources")
    plans=[]
    for uid,r in records.items():
        names={}; commands={}
        def add(label, raw):
            if not isinstance(raw,list) or len(raw)>12 or any(type(cmd)!=int or cmd not in (1,2,3) for cmd in raw):
                raise ValueError("invalid Habitat command sequence")
            sequence=tuple(raw)
            # Preserve one render and one confirmation for identical control paths.
            if sequence not in commands:
                commands[sequence]="stay" if not raw else ("forward" if raw==[1] else "cmd_"+"".join(map(str,raw)))
            names[label]=commands[sequence]
        if r["acquired"]:
            add("shared/stay",[]);add("shared/forward",[1])
        for group,table in zip(("root","relay"),decisions):
            for label,raw in table[uid]["controls"].items():
                add(group+"/"+label,raw)
        plans.append(dict(row_sha256=uid,controls=names,commands={code:list(seq) for seq,code in commands.items()}))
    out.mkdir(exist_ok=False)
    fp=out/"choices.jsonl";fp.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in plans))
    meta=dict(source_sha=ready["sources_sha256"],registration_sha=ready["manifest_sha256"],root_sha=rootsha,relay_sha=relaysha,
              root_path=str(rootpath),relay_path=str(relaypath),n=len(plans),unique_source_command_pairs=sum(len(r["commands"]) for r in plans),
              selected_source_count=sum(bool(r["commands"]) for r in plans),choices_sha=digest(fp.read_bytes()))
    (out/"locked.json").write_text(json.dumps(meta,indent=2));print(meta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("root",type=Path);p.add_argument("root_sha");p.add_argument("relay",type=Path);p.add_argument("relay_sha");p.add_argument("out",type=Path)
    a=p.parse_args();lock(a.source,a.root,a.root_sha,a.relay,a.relay_sha,a.out)
