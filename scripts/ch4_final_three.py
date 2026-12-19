"""One fresh, three-RGB request to a local vLLM server, with an auditable input gate."""
import argparse
import base64
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import re
import sys
import time

from PIL import Image


TARGET = "couch"
PROMPT = """Assess one candidate for the target category couch (sofa, loveseat or settee).
Use only the three full RGB views below. In each view the box in pixel coordinates
[left, top, right, bottom] is an approximate region of attention, not a known label.
The camera positions and directions share a reference. Horizontal distances are
in metres, positive yaw turns left and positive pitch looks up, both in degrees.
First check whether the regions depict the same physical item. Compare geometry,
materials, seams, the ends of the object and stable surrounding landmarks across
views. Allow viewpoint changes, partial visibility, and changes in image scale.
Identify the object in the regions, not an unrelated object elsewhere in the room.
Check how seat, back, arm structure and base fit together. Contrast a sleeping
surface and headboard with an upholstered seat. Pillows by themselves do not
identify the item. Do not require every couch to have arms or a particular style.
Use complementary observations. Do not vote by image count. State a brief visible
observation or limitation for each image. Describe the strongest counterevidence,
or say none visible. Give a joint verdict. Use positive only if the same object
is supported as a couch, negative only if that same object is clearly not a couch.
Use unknown if association is different or uncertain or identification is unresolved.
Return only the required JSON object. Do not infer task success or a stopping location."""
SCHEMA = {
    "type": "object",
    "properties": {
        "view_1": {"type": "string"},
        "view_2": {"type": "string"},
        "view_3": {"type": "string"},
        "association_evidence": {"type": "string"},
        "same_instance": {"type": "string", "enum": ["same", "different", "uncertain"]},
        "couch_vs_bed": {"type": "string"},
        "contradictions": {"type": "string"},
        "joint_evidence": {"type": "string"},
        "verdict": {"type": "string", "enum": ["positive", "negative", "unknown"]},
    },
    "additionalProperties": False,
}
SCHEMA["required"] = list(SCHEMA["properties"])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(data):
    def pairs(kvs):
        result = dict(kvs)
        check(len(kvs) == len(result), "duplicate JSON key")
        return result

    def invalid(x):
        raise ValueError("invalid JSON number " + x)

    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vector(v):
    return (isinstance(v, list) and len(v) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in v))


def verify_last_round(doc, ledger):
    check(ledger["state"]=="ready" and ledger["events"], "round incomplete")
    for key in ("uid","track_id","round_id"):
        check(ledger[key]==doc[key], "ledger mismatch")
    rid=ledger["round_id"]
    check(1<=rid<=3 and rid==max(e["round"] for e in ledger["events"]), "not the final round")
    valid=[e for e in ledger["events"] if e["round"]==rid and e["valid"]]
    check(len(valid)==3 and valid[-1]["outcome"]=="recheck", "last round needs three valid images")
    target={"A":-45,"B":0,"C":45}
    check({v["station"] for v in doc["views"]}==set(target), "duplicate or missing angle")
    check(set(ledger["certified"])=={v["name"] for v in doc["views"]}, "uncertified image")
    for e,v in zip(valid,doc["views"]):
        check(v["round_id"]==rid and v["name"]==e["frame"] and
              v["nominal_angle"]==target[v["station"]]==e["angle"], "mixed stations or rounds")


def read_round(folder):
    manifest = (folder / "review_manifest.json").read_bytes()
    doc = strict_json(manifest)
    keys = ("uid", "round_id", "track_id")
    for k in keys:
        check(type(doc[k]) in (str, int) and str(doc[k]).strip(), "invalid " + k)
    views = doc["views"]
    check(isinstance(views, list) and len(views) == 3, "three designated views required")
    if (folder / 'rounds.json').exists() or 'rounds_sha256' in doc:
        data=(folder / 'rounds.json').read_bytes()
        check(sha(data)==doc.get('rounds_sha256'), 'wrong round ledger')
        verify_last_round(doc,strict_json(data))
    rows, inputs = [], []
    for v in views:
        check(v["valid"] is True, "unverified station")
        check(all(v.get(k, doc[k]) == doc[k] for k in keys), "mixed round or track")
        name, pose, bbox, step = v["name"], v["pose"], v["bbox"], v["t"]
        check(re.fullmatch(r"[A-Za-z0-9_-]+", name), "unsafe image stem")
        check(type(step) is int and step >= 0 and (not rows or step > rows[-1]["t"]),
              "invalid frame order")
        check(vector(pose) and vector(bbox), "four finite pose and box coordinates required")
        check(0 <= bbox[0] < bbox[2] <= 640 and 0 <= bbox[1] < bbox[3] <= 480,
              "box outside 640 x 480 RGB")
        gaps = [math.dist(pose[:2], item["pose"][:2]) for item in rows]
        check(all(d >= .20 for d in gaps), "insufficient separation of actual camera centres")
        path = folder / (name + ".png")
        check(path.is_file() and not path.is_symlink(), "expected a regular PNG")
        png = path.read_bytes()
        with Image.open(io.BytesIO(png)) as im:
            check(im.format == "PNG" and im.mode == "RGB" and im.size == (640, 480)
                  and getattr(im, "n_frames", 1) == 1, "expected one native RGB frame")
            rgb_hash = sha(im.tobytes())
        check(rgb_hash == v["rgb_sha256"], "RGB mismatch for " + name)
        check(all(item["name"] != name and item["rgb_sha256"] != rgb_hash for item in rows),
              "repeated frame or station")
        keys_only = {"pose_forward_left_yaw_pitch": pose, "bbox_xyxy": bbox}
        slot = "view_" + str(len(rows) + 1)
        rows.append(dict(slot=slot, name=name, t=step, pose=pose, bbox=bbox, valid=True,
                         png_sha256=sha(png), rgb_sha256=rgb_hash, previous_baselines_m=gaps))
        inputs.append({"type": "text", "text": slot + " " + json.dumps(keys_only)})
        inputs.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}})
    return dict(manifest_sha256=sha(manifest), views=rows, **{k: doc[k] for k in keys}), inputs


def make_request(model, inputs, target=TARGET):
    if target==TARGET:
        prompt= PROMPT
        schema=SCHEMA
    else:
        check(target in {'toilet','chair','tv','potted plant','bed'}, 'unknown category')
        prompt=f"""Assess one candidate for the target category {target} using only the three full RGB views.
Each bounding box [left, top, right, bottom] is an approximate attention region, not a label.
Camera positions are in metres in a shared forward-left frame. Yaw and pitch in degrees.
Check whether all three regions depict the same physical object using stable context, material,
edges and structural details. Consider viewpoint-dependent occlusion and alternative categories.
Describe discriminative features or limitations in each image and the strongest contrary evidence.
Use complementary information, do not count votes. Do not rely on an unrelated object nearby.
Use positive if the same item is clearly the target, negative if clearly another category,
and unknown if the identity or association is uncertain. Do not infer a stopping location."""
        schema=strict_json(json.dumps(SCHEMA).replace('couch_vs_bed','category_alternatives'))
    content = [{"type": "text", "text": prompt}] + inputs
    payload = dict(model=model, messages=[dict(role="user", content=content)],
                   temperature=0, seed=0, max_tokens=1024, n=1, stream=False,
                   chat_template_kwargs={"enable_thinking": False},
                   response_format={"type": "json_schema", "json_schema": {
                       "name": "three_view_review", "strict": True, "schema": schema}})
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf8")
    # Audit the serialized image sequence, not just the input manifest.
    sent = strict_json(body)
    parts = sent["messages"][0]["content"]
    urls = [part["image_url"] for part in parts if part["type"] == "image_url"]
    check(len(sent["messages"]) == 1 and len(urls) == 3, "incorrect request composition")
    for image in urls:
        prefix, data = image.pop("url").split(",", 1)
        check(prefix == "data:image/png;base64", "unexpected image transport")
        image["png_sha256"] = sha(base64.b64decode(data, validate=True))
    return body, sent, [item["png_sha256"] for item in urls]


def call(port, path, body=None, *, timeout=180):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST" if body else "GET", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        text = response.read().decode("utf8")
        check(response.status == 200, "HTTP %s: %s" % (response.status, text[:800]))
        return strict_json(text)
    finally:
        conn.close()


def parse_answer(reply, model, target=TARGET):
    check(reply["model"] == model and len(reply["choices"]) == 1, "unexpected model or count")
    choice = reply["choices"][0]
    check(choice["finish_reason"] == "stop", "truncated or interrupted completion")
    data = strict_json(choice["message"]["content"])
    schema=SCHEMA if target==TARGET else strict_json(json.dumps(SCHEMA).replace('couch_vs_bed','category_alternatives'))
    check(type(data) is dict and set(data) == set(schema["required"]), "response key mismatch")
    for key, field in schema["properties"].items():
        val = data[key]
        check(type(val) is str and val.strip(), "missing text: " + key)
        if "enum" in field:
            check(val in field["enum"], "invalid value: " + key)
    check(data["same_instance"] == "same" or data["verdict"] == "unknown",
          "cross-instance verdict rejected")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=17669)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    args = parser.parse_args()
    check(1 <= args.port <= 65535, "invalid loopback port")
    start = time.monotonic()
    result = dict(model=args.model, port=args.port, target=TARGET, verdict=None, parse_ok=False,
                  script_sha256=sha(Path(__file__).read_bytes()), start_unix_s=time.time(),
                  submitted=0)
    with args.output.open("x", encoding="utf8") as f:
        try:
            meta, inputs = read_round(args.folder)
            result.update(meta)
            target=strict_json((args.folder/'review_manifest.json').read_bytes()).get('target',TARGET)
            result['target']=target
            body, audit, hashes = make_request(args.model, inputs,target)
            check(hashes == [v["png_sha256"] for v in meta["views"]], "reordered images")
            result.update(request_sha256=sha(body), request_redacted=audit, png_sequence=hashes)
            models = call(args.port, "/v1/models")
            info, = [entry for entry in models["data"] if entry["id"] == args.model]
            result["model_info"] = info
            match = re.search(r"/snapshots/([a-f0-9]{40})", str(info.get("root", "")))
            result["served_revision"] = match.group(1) if match else None
            then = time.monotonic()
            result["submitted"] = 1
            reply = call(args.port, "/v1/chat/completions", body)
            result.update(raw_response=reply, inference_request_s=time.monotonic() - then)
            parsed = parse_answer(reply, args.model,target)
            result.update(parsed=parsed, verdict=parsed["verdict"], parse_ok=True)
        except Exception as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)
        finally:
            result["elapsed_s"] = time.monotonic() - start
            json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    if not result["parse_ok"]:
        sys.exit(result["error"])
    print(json.dumps(result["parsed"], ensure_ascii=False))


if __name__ == "__main__":
    main()
