"""Apply the historical couch reviewer to an RGB image with one predicted object contour."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time


DEPLOYED = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b/vlfm")
API = DEPLOYED / "vlm/openai_api.py"
POLICY = DEPLOYED / "policy/base_objectnav_policy.py"
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SOURCE_HASHES = {
    API: "6932dbfcd7de23c0ff649a3df8b9a0e64ba516e8c0a70b0e8afe022abb10217c",
    POLICY: "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d",
}


def load_reviewer():
    for path, expected in SOURCE_HASHES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Deployed source differs from the audited version: {path}")
    spec = importlib.util.spec_from_file_location("baseline_vqa", API)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    tree = ast.parse(POLICY.read_bytes())
    parser = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "parse_vqa_binary_answer")
    namespace = {"re": re}
    exec(compile(ast.Module(body=[parser], type_ignores=[]), str(POLICY), "exec"), namespace)
    return api.OpenAI_API.__new__(api.OpenAI_API), namespace["parse_vqa_binary_answer"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", required=True, type=int, help="Dedicated loopback Qwen3.5-9B service.")
    p.add_argument("annotations", nargs="+", type=Path, help="Native 640x480 single-contour PNGs.")
    args = p.parse_args()
    import cv2
    import httpx
    from openai import OpenAI

    reviewer, parse = load_reviewer()
    readouts = []
    for image_file in args.annotations:
        image_file = image_file.resolve(strict=True)
        out_file = image_file.with_name(image_file.stem + ".qwen.json")
        if out_file.exists() or any(out_file == row[1] for row in readouts):
            raise FileExistsError(out_file)
        bgr = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (480, 640, 3) or image_file.suffix.lower() != ".png":
            raise ValueError(f"Expected a native 640x480 annotated PNG: {image_file}")
        readouts.append((image_file, out_file, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    url = f"http://127.0.0.1:{args.port}/v1"
    timeout = httpx.Timeout(180.0, connect=5.0)
    with httpx.Client(trust_env=False, timeout=timeout) as http:
        models = http.get(url + "/models")
        models.raise_for_status()
        info = next((entry for entry in models.json()["data"]
                     if entry["id"] == MODEL and REVISION in entry.get("root", "")), None)
        if info is None:
            raise RuntimeError(f"Historical model and revision not listed at {url}.")
        reviewer.gpt_client = OpenAI(api_key="local", base_url=url, http_client=http,
                                     timeout=timeout, max_retries=0)
        reviewer.model = MODEL
        reviewer.request_kwargs = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        for image_file, out_file, rgb in readouts:
            start = time.monotonic()
            answer = reviewer.detection_refinement(rgb, "couch")
            elapsed = time.monotonic() - start
            try:
                verdict, parse_ok = parse(answer), True
            except ValueError:
                verdict, parse_ok = "no", False
            record = dict(
                input=str(image_file), png_sha256=hashlib.sha256(image_file.read_bytes()).hexdigest(),
                rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), model_info=info, url=url,
                request_kwargs=reviewer.request_kwargs, category="couch", elapsed_s=elapsed,
                source_hashes={str(k): v for k, v in SOURCE_HASHES.items()},
                raw_answer=answer, decision=verdict, parse_ok=parse_ok,
            )
            with out_file.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
            print(f"{image_file.name}: {verdict} (parse_ok={parse_ok})", flush=True)


if __name__ == "__main__":
    main()
