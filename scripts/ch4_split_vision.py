"""Pin each of the two frozen perception servers independently on shared GPUs."""
import hashlib
import sys
from ch4_single_env import HARNESS, FROZEN

if __name__ == '__main__':
    src = HARNESS/'services.py'
    assert hashlib.sha256(src.read_bytes()).hexdigest() == FROZEN[src.name]
    sys.path.insert(0, str(HARNESS))
    code = src.read_text()
    assert sys.argv[sys.argv.index('--kind')+1] == 'vision'
    # Reuse the two independent GPU slots of the original service lease.
    old = '(a.kind!="vision" and gpu_mem[a.qgpu]<21500) or (a.kind!="qwen" and gpu_mem[a.vision_gpu]<3600)'
    new = 'gpu_mem[a.qgpu]<1800 or gpu_mem[a.vision_gpu]<2200'
    assert code.count(old) == code.count('(2,"sam",a.vision_gpu)') == 1
    code = code.replace(old,new).replace('(2,"sam",a.vision_gpu)', '(2,"sam",a.qgpu)')
    exec(compile(code,str(src),'exec'),dict(__name__='__main__', __file__=str(src)))
