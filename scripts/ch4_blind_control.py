"""Negative control: show only goal name, keeping the blind classifier and decoder fixed."""
import json
from pathlib import Path
import argparse
import ch4_blind_review as b

def visible(body,goal):
    text=body['messages'][0]['content'][0]
    assert text['text'].startswith(b.PROMPT)
    text['text'] += '\nNavigation goal category: '+goal
    return body

def build(w,base):
    import ch4_prompt_replay as replay
    row,raw,engine=b.build(w,base)
    packet=visible(json.loads(raw),row['target'])
    encoded=replay.serialize(packet)
    row.update(blind_sha=row['request_sha'],request_sha=replay.sha(encoded),
               prompt=packet['messages'][0]['content'][0]['text'])
    return row,encoded,engine

if __name__=='__main__':
    import ch4_prompt_replay as replay
    ap=argparse.ArgumentParser()
    ap.add_argument('dir',type=Path)
    ap.add_argument('--lane',type=int,required=True)
    ap.add_argument('--lanes',type=int,default=3)
    opt=ap.parse_args()
    assert 0<=opt.lane<opt.lanes<=39
    replay.run(opt.dir.resolve(),opt.lane,opt.lanes,False,build=build,judge=b.judge)
