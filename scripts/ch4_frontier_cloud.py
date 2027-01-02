"""Isolated first strong TV box in a fixed frontier fork. Default Qwen call is
captured to disk, without a client. No geometry from semantic labels."""
import sys,os,json,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
def read(f):return json.loads(f.read_bytes())
def run():
 root,w,folder,detect,out=map(Path,sys.argv[1:])
 out.mkdir(exist_ok=False);os.chdir(out)
 hist=root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
 sys.path[:]=[str(w),*filter(None,read(hist)['paths'])]
 import numpy as np, cv2, torch
 from PIL import Image
 from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
 from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix
 from vlfm.vlm.sam import MobileSAM
 from vlfm.vlm.openai_api import OpenAI_API
 torch.set_num_threads(1);cv2.setNumThreads(1);np.random.seed(100)
 sam=MobileSAM(str(w/'data/mobile_sam.pt'),device='cpu')
 output=[]
 det={x['name']:x['raw'] for x in map(json.loads,detect.read_bytes().splitlines())}
 for letter,arm in read(folder/'result.json')['arms'].items():
  om=ObjectPointCloudMap(erosion_size=5);om.reset()
  first=True
  for row in arm['route']:
   stem=row['name']
   assert stem in det
   item=det[stem]
   boxes=[(sc,b) for l,sc,b in zip(item['phrases'],item['logits'],item['boxes']) if l=='tv' and sc>=.8]
   if not boxes:continue
   sc,b=max(boxes)
   bbox=np.rint(np.array(b)*[640,480,640,480]).astype(int)
   rgb=np.array(Image.open(folder/(stem+'.png')))
   jpg=cv2.imdecode(cv2.imencode('.jpg',rgb,[cv2.IMWRITE_JPEG_QUALITY,90])[1],cv2.IMREAD_ANYCOLOR)
   mask=sam.segment_bbox(jpg,bbox).astype('uint8')
   depth=np.load(folder/(stem+'_depth.npy')).astype('f')
   frame=xyz_yaw_to_tf_matrix(np.r_[row['xy'],.88],np.deg2rad(row['yaw']))
   f=320/np.tan(np.deg2rad(39.5))
   om.update_map('tv',np.clip((depth-.5)/4.5,0.,1.),mask,frame,.5,5.,f,f)
   target=om.get_best_object('tv',np.asarray(row['xy'])).tolist() if om.has_object('tv') else None
   report=dict(stem=stem,t=row['t'],score=sc,bbox=bbox.tolist(),samples=int(mask.sum()),
               measured=int(((mask>0)&(depth<5)).sum()),trusted=int(((mask>0)&(depth<=4.75)).sum()),
               cloud=len(om.clouds.get('tv',[])),xy=target)
   print(report,flush=True);output.append(report)
   Image.fromarray(mask*255).save(stem+'_mask.png')
   if first:
    contours,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    marked=cv2.drawContours(rgb.copy(),contours,-1,(255,0,0),2)
    Image.fromarray(marked).save(stem+'_query.png')
    client=OpenAI_API.__new__(OpenAI_API)
    def capture(**kwargs):
     with open(stem+'.json','x')as f:json.dump(kwargs,f)
     return NS(choices=[NS(message=NS(content='offline request captured'))])
    client.model='Qwen/Qwen3.5-9B'
    client.request_kwargs=dict(seed=0,temperature=0,chat_template_kwargs={'enable_thinking':False},max_tokens=192)
    client.gpt_client=NS(chat=NS(completions=NS(create=capture)))
    client.detection_refinement(marked,'tv');first=False
 with open('trace.json','x') as f:json.dump(output,f)
if __name__=='__main__':run()
