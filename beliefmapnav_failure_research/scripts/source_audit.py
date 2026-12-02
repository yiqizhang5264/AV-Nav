"""Fingerprint pinned Git blobs, adapter reconstructions and deployed source. CPU only."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


UPSTREAM = "c9800d09c2e0f0203a0efbee976d421afade7456"
PATCHES = (
    "runtime", "import_time", "cpu_dino_timeout", "complete_split",
    "unknown_category_schema", "initialization_12_turns", "model_env",
    "qwen35_no_thinking", "video_map_bounds", "vqa_answer_parser",
    "vqa_answer_parser_v2",
)
SOURCE_DIRS = ("config", "docker", "habitat_lab", "scripts", "vlfm")


def relevant(name):
    p = Path(name)
    return p.suffix in (".py", ".yaml", ".sh") or p.name in (
        "Dockerfile", "requirements.txt", "classes.txt",
    )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def functions_in(data):
    result = {}
    tree = ast.parse(data)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            result[node.name] = sha(ast.dump(node).encode())
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    result[node.name + "." + sub.name] = sha(ast.dump(sub).encode())
    return result


def write_new(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write("\n")


def source_paths(root):
    paths = list(root.glob("*"))
    for name in SOURCE_DIRS:
        paths.extend((root / name).rglob("*"))
    return sorted(p for p in paths if relevant(p.name) and p.is_file())


def reference(args):
    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(args.repo), *cmd])
    names = [s for s in git("ls-tree", "-r", "--name-only", UPSTREAM).decode().splitlines()
             if relevant(s)]
    result = {"upstream": UPSTREAM, "patch_sha256": {}, "patch_unmatched": [], "files": {}, "upstream_functions": {},
              "archive_sha256": digest(args.archive), "module_ast": {}}
    with tarfile.open(args.archive) as archive:
        by_name = {m.name.removeprefix("./"): m for m in archive.getmembers() if m.isfile()}
        archive_files = {name: archive.extractfile(by_name[name]).read() for name in names}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # Initialize a standalone repository so git apply cannot discover a parent repository.
        subprocess.run(["git", "init", "-q", temp], check=True)
        for name in names:
            data = git("show", f"{UPSTREAM}:{name}")
            fp = root / name
            fp.parent.mkdir(exist_ok=True, parents=True)
            fp.write_bytes(data)
            local = args.repo / name
            result["files"][name] = {"upstream": sha(data)}
            result["files"][name]["source_archive"] = sha(archive_files[name])
            if name.endswith(".py"):
                result["upstream_functions"][name] = functions_in(data)
                result["module_ast"][name] = {"upstream": sha(ast.dump(ast.parse(data)).encode())}
            if local.is_file():
                result["files"][name]["local_lf"] = sha(local.read_bytes().replace(b"\r\n", b"\n"))
        previous = {name: digest(root / name) for name in names}
        for adapter in PATCHES:
            patch = args.adapters / f"official_c9800d0_{adapter}.patch"
            raw_patch = patch.read_bytes()
            if adapter == "vqa_answer_parser":
                raw_patch = subprocess.check_output(["git", "-C", str(args.adapters), "show",
                    "ca97a0ef8a3d5a07b6e1836db1d967b61e8376d3:adapters/beliefmapnav/official_c9800d0_vqa_answer_parser.patch"])
                # Context in the published policy has trailing spaces, removed when the
                # server patch was produced. Compare reconstructed modules by AST too.
                policy = root / "vlfm/policy/base_objectnav_policy.py"
                policy.write_bytes(b"\n".join(line.rstrip() for line in policy.read_bytes().split(b"\n")))
            result["patch_sha256"][adapter] = sha(raw_patch)
            applied = subprocess.run(["git", "-C", temp, "-c", "core.autocrlf=false", "apply",
                                      "--ignore-space-change", "--binary", "-"], input=raw_patch)
            if applied.returncode:
                result["patch_unmatched"].append(adapter)
                continue
            for name, history in result["files"].items():
                key = digest(root / name)
                if key != previous[name]:
                    history[adapter] = key
                    if name.endswith(".py"):
                        result["module_ast"][name][adapter] = sha(ast.dump(ast.parse((root/name).read_bytes())).encode())
                    previous[name] = key
    write_new(args.output, result)


def deployed(args):
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    files = ref["files"]
    output = {"upstream": ref["upstream"], "scope": "tracked source/config and extra code in named directories",
              "reference_sha256": digest(args.reference), "snapshots": {}}
    for root in args.root:
        entries = {}
        for path in source_paths(root):
            name = path.relative_to(root).as_posix()
            data = path.read_bytes()
            value = sha(data)
            variants = files.get(name, {})
            normalized = sha(data.replace(b"\r\n", b"\n"))
            entries[name] = {"sha256": value, "matches": [k for k, v in variants.items() if v == value],
                             "matches_lf": [k for k, v in variants.items() if v == normalized]}
            if name.endswith(".py") and "upstream" not in entries[name]["matches"]:
                old = ref["upstream_functions"].get(name, {})
                new = functions_in(path.read_bytes())
                entries[name]["changed_functions"] = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
                full = sha(ast.dump(ast.parse(data)).encode())
                entries[name]["module_ast_matches"] = [k for k,v in ref["module_ast"].get(name, {}).items() if v == full]
        backups = {p.name: digest(p) for p in (root / "vlfm/policy").glob("base_objectnav_policy.py.*")
                   if p.is_file()}
        markers = {name: (root / name).read_text().strip() for name in (".source_commit", ".source_archive_sha256")
                   if (root / name).is_file()}
        weights = {}
        if args.weights:
            for p in sorted((root / "data").iterdir()):
                if p.suffix in (".pt", ".pth") and p.is_file():
                    weights[p.name] = {"sha256": digest(p), "size": p.stat().st_size, "realpath": str(p.resolve())}
        output["snapshots"][str(root)] = {
            "markers": markers, "files": entries, "backup_sha256": backups, "weights": weights,
            "missing": sorted(set(files) - set(entries)),
            "different_from_upstream": [k for k, v in entries.items() if "upstream" not in v["matches"]],
        }
    write_new(args.output, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    ref = modes.add_parser("reference")
    ref.add_argument("--repo", required=True, type=Path)
    ref.add_argument("--adapters", required=True, type=Path)
    ref.add_argument("--archive", required=True, type=Path)
    dep = modes.add_parser("deployed")
    dep.add_argument("--root", action="append", required=True, type=Path)
    dep.add_argument("--reference", required=True, type=Path)
    dep.add_argument("--weights", action="store_true")
    for mode in (ref, dep):
        mode.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (reference if args.command == "reference" else deployed)(args)
