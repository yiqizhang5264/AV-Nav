"""Verify an independently committed online navigation adapter and its immutable inference inputs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from types import MappingProxyType


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def readonly(x):
    if isinstance(x,dict):return MappingProxyType({k:readonly(v) for k,v in x.items()})
    if isinstance(x,list):return tuple(readonly(v) for v in x)
    return x


def verify(path,digest):
    path=Path(path)
    if not re.fullmatch('[0-9a-f]{64}',digest) or sha(path)!=digest:
        raise ValueError('Frozen candidate artifact SHA mismatch')
    a=json.loads(path.read_bytes())
    if (a.get('schema')!='ch4-online-adapter-v1' or a.get('status')!='frozen' or not a.get('method_id') or
            a.get('canonical_runner_commit')!='52dd9ab7574fceead2595aa9de979be52eae987a'):
        raise ValueError('Missing independent, frozen candidate declaration')
    if not re.fullmatch('[0-9a-f]{40}',a['git_commit']):raise ValueError('Candidate must name a full Git commit')
    repo=Path(a['worktree']).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(repo),*args])
    if git('rev-parse','HEAD').decode().strip()!=a['git_commit'] or git('status','--porcelain','--untracked-files=normal').strip():
        raise ValueError('Candidate worktree is dirty or on a different commit')
    for key in ('entrypoint','config'):
        ref=a[key];relative=Path(ref['relative_path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Candidate source must be inside registered worktree')
        source=(repo/relative).resolve()
        if repo not in source.parents or sha(source)!=ref['sha256']:raise ValueError('Candidate source/config changed')
        original=git('show',a['git_commit']+':'+relative.as_posix())
        if hashlib.sha256(original).hexdigest()!=ref['sha256']:raise ValueError('Candidate file differs from its Git blob')
    if not isinstance(a['models'],dict):raise ValueError('Declare each additional learned model or the empty map')
    for name,ref in a['models'].items():
        if not name or sha(Path(ref['path']).resolve())!=ref['sha256']:raise ValueError('Candidate model input changed')
    for k in ('shared_services_sha256','native_environment_sha256'):
        if not re.fullmatch('[0-9a-f]{64}',a[k]):raise ValueError('Missing native base model/runtime identity')
    if not a.get('development_evidence') or a.get('used_privileged_online_inputs') is not False:
        raise ValueError('Online inputs and training/development provenance are required')
    for evidence in a['development_evidence']:
        if evidence['role'] not in ('fit','development','historical_discovery') or sha(Path(evidence['path']))!=evidence['sha256']:
            raise ValueError('Invalid development-only evidence')
    return a


def install(path,digest,out):
    a=verify(path,digest);repo=Path(a['worktree']).resolve()
    source=repo/a['entrypoint']['relative_path']
    config=json.loads((repo/a['config']['relative_path']).read_bytes())
    models={k:str(Path(v['path']).resolve()) for k,v in a['models'].items()}
    spec=importlib.util.spec_from_file_location('ch4_frozen_method_'+a['git_commit'][:12],source)
    mod=importlib.util.module_from_spec(spec)
    # Keep native package search precedence; appended method directory supports its own auxiliary modules.
    sys.path.append(str(repo));sys.path.append(str(source.parent))
    spec.loader.exec_module(mod)
    mod.install(config=readonly(config),models=readonly(models),output_dir=out)
    receipt=dict(artifact_sha256=digest,method_id=a['method_id'],git_commit=a['git_commit'],
                 entrypoint_sha256=a['entrypoint']['sha256'],config_sha256=a['config']['sha256'],
                 models={k:v['sha256'] for k,v in a['models'].items()},shared_services_sha256=a['shared_services_sha256'],
                 native_environment_sha256=a['native_environment_sha256'],source=str(source),
                 dispatch='canonical native baseline body with the independently frozen online adapter installed')
    with (out/'candidate_runtime.json').open('x') as f:json.dump(receipt,f,indent=2)
