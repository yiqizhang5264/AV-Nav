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
    exec(compile(code,str(src),'exec'),dict(__name__='__main__',__file__=str(src)))
