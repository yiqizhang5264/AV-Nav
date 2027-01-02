"""Isolated CPU FP32 YOLOv7 verification of saved branch frames. Independent of GT."""
from pathlib import Path
import os,sys,json,hashlib
def main():
 root,w,folder,out=map(Path,sys.argv[1:])
 out.mkdir(exist_ok=False)
 hist=root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
 os.environ.update(CUDA_VISIBLE_DEVICES='',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',YOLO_CONFIG_DIR=str(out/'config'))
 os.chdir(out)
 sys.path[:]=[str(w),str(w/'yolov7'),*filter(None,json.loads(hist.read_bytes())['paths'])]
 import numpy as np,torch,cv2
 torch.set_num_threads(1);cv2.setNumThreads(1)
 from vlfm.vlm.yolov7 import YOLOv7
 weight=w/'data/yolov7-e6e.pt'
 # Use the pinned loader without producing a traced_model.pt export.
 import vlfm.vlm.yolov7 as y
 y.TracedModel=lambda model,*args:model.eval()
 detector=YOLOv7(str(weight),half_precision=False)
 print('weight',hashlib.sha256(weight.read_bytes()).hexdigest(),flush=True)
 with (out/'detections.jsonl').open('x') as f:
  for file in sorted(folder.glob('*.png')):
   if file.name.endswith('_ids.png'):continue
   rgb=cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
   image=cv2.imdecode(cv2.imencode('.jpg',rgb,[cv2.IMWRITE_JPEG_QUALITY,90])[1],cv2.IMREAD_ANYCOLOR)
   raw=detector.predict(image).to_json()
   print(json.dumps(dict(name=file.stem,raw=raw)),file=f,flush=True)
if __name__=='__main__':main()
