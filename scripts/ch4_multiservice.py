"""Reuse the time-limited isolated service launcher with the triplet image budget."""
from pathlib import Path
import hashlib,sys
from ch4_single_env import HARNESS,FROZEN
if __name__=='__main__':
    src=HARNESS/'services.py'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==FROZEN[src.name]
    sys.path.insert(0,str(HARNESS))
    code=src.read_text()
    key='cmd[cmd.index("--port")+1]=str(port)'
    assert code.count(key)==1
    code=code.replace(key,key+'\n                cmd[cmd.index("--limit-mm-per-prompt")+1]=json.dumps(dict(image=3,video=0))')
    if '--bounded-cache' in sys.argv:
        sys.argv.remove('--bounded-cache')
        # Single request, same weights, precision, prompt and three images.
        # Limit vLLM profiling overhead on a shared GPU.
        code=code.replace(key,key+'\n                cmd.extend(["--max-num-batched-tokens","4096",'
                               '"--kv-cache-memory-bytes","805306368","--cpu-offload-gb","2"])')
    exec(compile(code,str(src),'exec'),dict(__name__='__main__',__file__=str(src)))
