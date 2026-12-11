"""Diagnostic camera prelude at a registered RGB during native initialization."""
import hashlib
import json
from pathlib import Path


def install(spec,out):
    from vlfm.policy.base_objectnav_policy import TorchActionIDs_plook
    from vlfm.policy.habitat_policies import HabitatMixin
    meta=json.loads(Path(spec).read_text())
    if set(meta) not in ({"source_rgb","commands"},{"source_rgb","commands","release"}) or any(a not in (1,2,3) for a in meta["commands"]):
        raise ValueError("Expected an observation hash and a movement sequence")
    release=meta.get("release")
    if release not in (None,"new_positive_review","native_goal_available"):
        raise ValueError("Unknown camera termination comparison")
    if len(meta["source_rgb"])!=64 or len(meta["commands"])>24:
        raise ValueError("Unregistered visual fork")
    actions={1:TorchActionIDs_plook.MOVE_FORWARD,2:TorchActionIDs_plook.TURN_LEFT,
             3:TorchActionIDs_plook.TURN_RIGHT}
    log=out/"initial_fork.jsonl"
    log.touch(exist_ok=False)
    def emit(**fields):
        with log.open("a") as stream:
            stream.write(json.dumps(fields)+"\n")
    native_act,native_init=HabitatMixin.act,HabitatMixin._initialize
    started=False
    index=0
    last_t=None
    rgb_hash=None
    if release=="new_positive_review":
        from research.chapter4.live_adapter import _FRAME
        from vlfm.policy.base_objectnav_policy import parse_vqa_binary_answer
        from vlfm.vlm.openai_api import OpenAI_API
        native_review=OpenAI_API.detection_refinement
        def review(client,*args,**kwargs):
            answer=native_review(client,*args,**kwargs)
            frame=_FRAME.get()
            if frame is not None and parse_vqa_binary_answer(answer)=="yes":
                frame.policy._ch4_fork_accepted_t=int(frame.policy._num_steps)
            return answer
        OpenAI_API.detection_refinement=review

    def act(p,observations,*args,**kwargs):
        nonlocal rgb_hash
        frame=observations["rgb"].detach().cpu().contiguous().numpy()
        rgb_hash=hashlib.sha256(frame.tobytes()).hexdigest()
        if started and last_t is not None and int(p._num_steps)==last_t+1 and index==len(meta["commands"]):
            emit(t=int(p._num_steps),event="post_prelude",rgb=rgb_hash)
        return native_act(p,observations,*args,**kwargs)

    def initiate(p):
        nonlocal started,index,last_t
        t=int(p._num_steps)
        if not started and rgb_hash==meta["source_rgb"]:
            started=True
            emit(t=t,event="trigger",rgb=rgb_hash)
        if started and index<len(meta["commands"]):
            ready=(release=="new_positive_review" and getattr(p,"_ch4_fork_accepted_t",-1)==t
                   or release=="native_goal_available" and p._object_map.has_object(p._target_object))
            if ready:
                emit(t=t,event="release",criterion=release,delivered=index,rgb=rgb_hash)
                index=len(meta["commands"])
            elif last_t is not None and t!=last_t+1:
                emit(t=t,event="native_interruption",delivered=index)
                index=len(meta["commands"])
            else:
                cmd=meta["commands"][index]
                index+=1
                last_t=t
                emit(t=t,event="prelude_action",sequence_index=index-1,action=cmd)
                return actions[cmd].to(p.device)
        return native_init(p)
    HabitatMixin.act=act
    HabitatMixin._initialize=initiate
