"""Serve the two frontier trials with the recorded local models. Start Qwen on first use."""
import argparse
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PORTS = {"sam": 16683, "yolov7": 16684, "qwen": 16661}
QWEN_PROXY = 16660


def request(port, path, method="GET", data=None, timeout=2):
    req = Request(f"http://127.0.0.1:{port}{path}", method=method, data=data,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--seconds", required=True, type=int)
    parser.add_argument("--qwen-upstream", type=int, help="Already managed loopback Qwen9B service")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    sys.path.insert(0, str(root / "scripts"))
    from supervise_closed_loop_gate import command_for_service, launch, stop_process
    output.mkdir(exist_ok=False)
    plan = {"ports": PORTS, "gpu": args.gpu}
    reference = root / "experiments/aa_wave1_20261203_01/services"
    procs = {}
    end = time.monotonic() + args.seconds
    stop = threading.Event()
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, lambda signum, frame: stop.set())
    with ExitStack() as stack:
        def start(name):
            cmd, cwd, env, meta = command_for_service(name, reference, output, plan)
            seconds = max(1, int(end - time.monotonic()))
            proc = launch(["timeout", "--kill-after=15s", f"{seconds}s", *cmd], cwd, env,
                          output / (name + ".log"))
            procs[name] = proc
            stack.callback(stop_process, proc)
            (output / (name + ".json")).write_text(json.dumps(dict(meta, pid=proc.pid,
                gpu=args.gpu, command=cmd, seconds=seconds), indent=2))

        def ready(name, path, method, timeout):
            latest = min(end, time.monotonic() + timeout)
            while time.monotonic() < latest and not stop.is_set():
                if procs[name].poll() is not None:
                    raise RuntimeError(f"{name} exited {procs[name].returncode}")
                try:
                    raw = request(PORTS[name], path, method)
                    if name != "qwen" or any(m["id"] == "Qwen/Qwen3.5-9B"
                            for m in json.loads(raw)["data"]):
                        return
                except (OSError, ValueError, KeyError):
                    pass
                stop.wait(1)
            raise TimeoutError(f"{name} readiness")

        class Qwen(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                try:
                    data = self.rfile.read(int(self.headers["Content-Length"]))
                    if args.qwen_upstream is None:
                        if "qwen" not in procs:
                            start("qwen")
                        ready("qwen", "/v1/models", "GET", 300)
                        qport = PORTS["qwen"]
                    else:
                        qport = args.qwen_upstream
                        latest = min(end, time.monotonic() + 300)
                        while time.monotonic() < latest:
                            try:
                                models = json.loads(request(qport, "/v1/models"))["data"]
                            except OSError:
                                stop.wait(1)
                                continue
                            if any(m["id"] == "Qwen/Qwen3.5-9B" for m in models):
                                break
                            raise ValueError("Upstream does not serve the frozen model")
                        else:
                            raise TimeoutError("Upstream unavailable")
                    reply = request(qport, self.path, "POST", data, timeout=240)
                except HTTPError as exc:
                    self.send_error(exc.code, "Local engine rejected request")
                    return
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    self.send_error(503, type(exc).__name__)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        for port in PORTS.values():
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
        proxy = stack.enter_context(HTTPServer(("127.0.0.1", QWEN_PROXY), Qwen))
        proxy.timeout = 1
        for name in ("sam", "yolov7"):
            start(name)
        ready("sam", "/mobile_sam", "OPTIONS", 120)
        ready("yolov7", "/yolov7", "OPTIONS", 120)
        (output / "ready.json").write_text(json.dumps(dict(plan, proxy=QWEN_PROXY,
                qwen_upstream=args.qwen_upstream, unix=time.time())))
        while (time.monotonic() < end and not stop.is_set() and not (output / "STOP").exists()):
            if any(p.poll() is not None for p in procs.values()):
                raise RuntimeError("An owned service exited early")
            proxy.handle_request()


if __name__ == "__main__":
    main()
