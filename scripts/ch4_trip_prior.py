"""Causal input to the geometry prior: images through t262 and target depth only."""
import argparse,base64,hashlib,json,math,time,sys,subprocess,http.client
from pathlib import Path
import numpy as np
import cv2

def digest(x):
    return hashlib.sha256(x).hexdigest()

def save(file,x):
    with file.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist())

def unit(angle):
    return np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))])

def measure(run):
    depth=np.load(run/'views/history_262.npz')['depth']
    mask=cv2.imread(str(run/'perception/history_262_yolov7_0_mask.png'),0)>0
    v,u=np.where(mask)
    z=depth[v,u]
    f=320/math.tan(math.radians(39.5))
    pts=np.c_[z,(319.5-u)*z/f,.88+(239.5-v)*z/f]
    # Use the lower front fascia to estimate the horizontal tangent, reject background.
    p=pts[(z>=.5)&(z<=min(5,np.quantile(z,.99)))]
    fascia=p[(p[:,2]>=.16)&(p[:,2]<=.40)]
    tangent=cv2.fitLine(fascia[:,:2].astype('float32').copy(),cv2.DIST_HUBER,0,.001,.001).flatten()[:2].astype(float)
    if tangent[0]<0:tangent=-tangent
    front=np.array([tangent[1],-tangent[0]])
    if front@np.median(p[:,:2],axis=0)>0:front=-front
    local=np.c_[p[:,:2]@tangent,p[:,:2]@front,p[:,2]]
    lo,hi=np.quantile(local,[.005,.995],axis=0)
    r=next(item for item in json.loads((run/'perception/results.json').read_bytes())['results'] if item['name']=='history_262')
    result=dict(image_shape=[640,480],focal_px=f,height=.88,HFOV=79.,depth_range=[.5,5],
        class_name='couch',score=r['yolo_boxes'][0]['score'],box_xyxy=r['yolo_boxes'][0]['xyxy'],
        mask_pixels=len(pts),raw_span_forward_left_up=np.ptp(pts,axis=0),robust_count=len(p),
        frame='metres: t262 origin on floor under camera; F=forward, L=left, U=up; positive yaw turns left',
        supported_tangent_FL=tangent,front_normal_toward_camera_FL=front,fascia_count=len(fascia),
        robust_bounds_along_tangent_front_up=[lo,hi],robust_span_length_depth_height=hi-lo,
        edge_contact_pixels=dict(left=int((u==0).sum()),bottom=int((v==479).sum())),
        median_FLU_at_left_cut=np.median(pts[u<=5],axis=0),median_FLU_at_right_end=np.median(pts[u>=u.max()-5],axis=0),
        visible_center_FLU=np.median(p,axis=0),robust_top_z_m=hi[2],floor_z_m=0.,
        caution="Mask meets crop boundaries; background at contour and a partial object. Front normal is an unsigned-axis hypothesis oriented towards the camera.")
    return result,p

def ask(port,paths,text):
    def get(m,path,body=None):
        c=http.client.HTTPConnection('127.0.0.1',port,timeout=180)
        c.request(m,path,body,headers={'Content-Type':'application/json'})
        r=c.getresponse()
        buf=r.read()
        c.close()
        if r.status!=200:raise RuntimeError((r.status,buf[:450]))
        return json.loads(buf)
    models=get('GET','/v1/models')['data']
    model=next(x for x in models if x['id']=='Qwen/Qwen3.5-9B')
    data=[{'type':'text','text':text}]
    for p in paths:
        data.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()}})
    req={'model':model['id'],'temperature':0.,'seed':0,'max_tokens':950,'messages':[{'role':'user','content':data}],
         'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_object'}}
    body=json.dumps(req).encode()
    start=time.monotonic()
    resp=get('POST','/v1/chat/completions',body)
    return dict(model=model,raw=resp,elapsed_s=time.monotonic()-start,request_sha256=digest(body),input_png_sha256={k.name:digest(k.read_bytes()) for k in paths},prompt=text)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--port',type=int,default=17669)
    args=ap.parse_args()
    run,out=args.run,args.out
    out.mkdir(exist_ok=False,parents=True)
    m,points=measure(run)
    save(out/'measurement.json',m)
    paths=[run/'views/history_260.png',run/'views/history_262.png',run/'perception/history_262_yolov7_0_annotation.png']
    prompt="""You are estimating size and frontal orientation BEFORE moving an indoor mobile camera. Three inputs: earlier wide context at t260, current RGB t262, then the SAME t262 image with segmentation outline. The third image is not an independent view. There is a suspected couch/bench at the left and bottom edge of the current frame. Consider a bed or chair as alternatives. Infer likely FULL outside arm-to-arm length, front-to-back depth and floor-to-back height, not just the measured visible subset. Use a broad couch prior (roughly 1.2-3.0 m long, 0.6-1.2 m deep, 0.6-1.2 m high, not a hard constraint), cues of the end arm, seat, soft furnishings, floor and the partial measured extents. Do not assign blanket full width to the partial point cloud. An arm on a visible end provides an anchor. Along the supported tangent, HIGH means the positive end, LOW the negative end. Does the missing part extend mainly toward lower or higher tangent coordinates? Determine whether the normal facing the camera plausibly points out of the front seat edge, or whether the opposite normal is better. Do not infer unseen detail as certain. Report confidence and a plausible interval for EACH dimension. Units metres. The provided metric geometry is:
"""+json.dumps(m,default=lambda a:a.tolist())+"""
Return one JSON object with these keys. length_m, depth_m, height_m are each arrays of three increasing numbers [lower, most_likely, upper]. missing_toward is one of LOW,HIGH,BOTH. front_sign is one of TOWARD_CAMERA, AWAY, UNKNOWN. observer_side is one of FRONT,OBLIQUE,SIDE,REAR,UNKNOWN. Include front_confidence, size_confidence (0..1), partial (boolean), occlusion, cues and uncertainty (concise strings)."""
    reply=ask(args.port,paths,prompt)
    save(out/'prior.json',reply)
    ans=json.loads(reply['raw']['choices'][0]['message']['content'])
    print(ans,flush=True)
    intervals=np.array([ans[k+'_m'] for k in ('length','depth','height')],float)
    assert intervals.shape==(3,3) and (np.diff(intervals,axis=1)>=0).all() and (intervals>0).all() and np.isfinite(intervals).all()
    # Project the VLM modes onto the set of shapes able to contain the inlier cloud.
    e=m['supported_tangent_FL']
    n=m['front_normal_toward_camera_FL']
    if ans['front_sign']=='AWAY' and float(ans['front_confidence'])>.5:n=-n
    local=np.c_[points[:,:2]@e,points[:,:2]@n,points[:,2]]
    lo,hi=np.quantile(local,[.005,.995],axis=0)
    size=np.maximum(intervals[:,1],[hi[0]-lo[0],hi[1]-lo[1],hi[2]])
    pad=(size[0]-hi[0]+lo[0])
    frac={'LOW':1.,'HIGH':0.,'BOTH':.5}[ans['missing_toward'].upper()]
    along=lo[0]-pad*frac+size[0]/2
    # Robust leading edge detected from the lower front fascia.
    edge=np.percentile(local[(local[:,2]>.16)&(local[:,2]<.4),1],90)
    near=np.clip(edge,hi[1],lo[1]+size[1])
    center=along*e+(near-size[1]/2)*n
    result=dict(size=size,center=center,tangent=e,front=n,intervals=intervals,front_yaw_deg=math.degrees(math.atan2(n[1],n[0])),
        role='Prior projected onto partial RGB-D support, no semantic mesh, no archived future views',
        coordinates='FL metres relative to t262; height measured from floor',model=ans,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        depth_file_sha256=digest((run/'views/history_262.npz').read_bytes()),mask_sha256=digest((run/'perception/history_262_yolov7_0_mask.png').read_bytes()))
    save(out/'geometry.json',result)
    print(size,center,n,flush=True)
if __name__=='__main__':
    main()
