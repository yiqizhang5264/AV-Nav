"""Unblind measured endpoints only after reproducing all seven signed source-only decisions."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

SEAL='6d98a215cdb5d1c810bc27b8aede74d04bfae7aab2d52c5c5a1e63ea00dc3352'
REVIEW_DIRS=('ch4_m3_crossing_f288_20261212_a','ch4_m3_expanded_review_20261212_a','ch4_m3_crossing_g60_20261212_a','ch4_m3_g60_review_20261212_a')


def read(path):return json.loads(path.read_text())


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def score(row,branch,case,previous,instance):
    z=row['branches'][branch];assert z['commands']==case['commands']
    boxes=[]
    for idx,b in enumerate(z['detections']):
        gt=b['gt'];legal=any(v['mask_iou']>=.5 for v in gt);same=any(v['instance']==instance and v['mask_iou']>=.5 for v in gt) if instance is not None else None
        review=previous.get((row['row_sha256'],branch,idx));verdict=None
        if review:
            if z['rgb_sha256']!=review['rgb_sha256'] or abs(b['confidence']-review['score'])>1.e-6 or max(abs(a-c) for a,c in zip(b['xyxy'],review['bbox']))>1.e-3:
                raise ValueError('Unbound visual review')
            verdict=review['parsed'] if review['parse_ok'] else None
        boxes.append(dict(index=idx,score=b['confidence'],gate=b['confidence']>=.8,mask_iou_by_legal_instance={v['instance']:v['mask_iou'] for v in gt},legal=legal,same=same,review=verdict,request=review['request_sha256'] if review else None,raw_review=review['raw_record'] if review else None))
    pixels=z['legal_pixels'];src_pixels=pixels[str(instance)] if instance is not None else None
    def pass_known(scope):
        if scope=='same' and instance is None:return None
        if not z['achieved']:return False
        eligible=[b for b in boxes if b['gate'] and b[scope]]
        if any(b['review']=='yes' for b in eligible):return True
        return None if any(b['review'] not in ('yes','no') for b in eligible) else False
    return dict(branch=branch,actions=len(z['commands']),actual_actions=[m['action'] for m in z['motions']],total_translation_m=sum(m['moved_m'] for m in z['motions']),achieved=z['achieved'],total_legal_pixels=sum(pixels.values()),source_instance_pixels=src_pixels,first_score=boxes[0]['score'] if boxes else None,detections=boxes,had_native_gate=any(b['gate'] for b in boxes),same_mask=any(b['same'] for b in boxes) if instance is not None else None,legal_mask=any(b['legal'] for b in boxes),native_reviewed_same=pass_known('same'),native_reviewed_legal=pass_known('legal'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('selections',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();sealed=a.selections/'sealed_choices.json';assert digest(sealed)==SEAL
    choices=read(sealed)['selection'];assert len(choices)==7
    for c in choices:assert digest(a.selections/(c['uid']+'.json'))==c['output_sha256']
    out=a.out;out.mkdir(parents=True,exist_ok=False);review={};paths={}
    for group in REVIEW_DIRS:
        folder=a.root/group/'reviews';assert folder.is_dir()
        for p in sorted(folder.glob('*.json')):
            d=read(p)
            if d.get('status')!='reviewed' or d['row_sha256'] not in {c['uid'] for c in choices}:continue
            key=(d['row_sha256'],d['arm'],d['box_index']);old=review.get(key)
            if old and any(old[k]!=d[k] for k in ['request_sha256','parsed','parse_ok','rgb_sha256']):raise ValueError('Conflicting frozen first reviews')
            review[key]=d;paths[str(p)]=digest(p)
    cases=[];ids={}
    for p in ('ch4_source_views_20261211_f288','ch4_source_views_20261211_g60'):
        path=a.root/p/'outcomes.jsonl';paths[str(path)]=digest(path);ids.update({r['row_sha256']:r for r in map(json.loads,path.read_text().splitlines())})
    for c in choices:
        uid=c['uid'];s=read(a.selections/(uid+'.json'));r=ids[uid];assert r['scene']==s['scene'] and r['row_index']==s['row_index'];g=r['branches']['stay']['detections'][0]['gt'];source=[q['instance'] for q in g if q['mask_iou']>=.5];assert len(source)<=1;instance=source[0] if source else None
        endpoints={k:score(r,k,v,review,instance) for k,v in s['candidates'].items()};chosen=dict(**c['choice'],stay='stay',forward='forward');cases.append(dict(uid=uid,scene=s['scene'],row_index=s['row_index'],cohort=s['cohort'],category=s['category'],source_instance=instance,chosen=chosen,endpoints=endpoints,cpu_s=s['cpu_s'],wall_s=s['wall_s'],ref_max_abs_difference=s['reference_max_abs_difference']))
    (out/'endpoints.json').write_text(json.dumps(dict(sealed_choices_sha256=SEAL,files=paths,cases=cases),indent=2,allow_nan=False))
    summary={}
    for split in ['fit','dev_case']:
        selected=[c for c in cases if c['cohort']==split];summary[split]={}
        for arm in selected[0]['chosen']:
            ev=[c['endpoints'][c['chosen'][arm]] for c in selected];summary[split][arm]=dict(n=len(ev),stay=sum(x['branch']=='stay' for x in ev),cost=sum(x['actions'] for x in ev),reached=sum(x['achieved'] for x in ev),any_legal_pixels=sum(x['total_legal_pixels']>0 for x in ev),same_pixels_in_reached=sum(bool(x['source_instance_pixels']) and x['achieved'] for x in ev),safe_source_bind=sum(x['source_instance_pixels'] is not None for x in ev),same_mask_reached=sum(bool(x['same_mask']) and x['achieved'] for x in ev),native_gate_reached=sum(x['had_native_gate'] and x['achieved'] for x in ev),native_true_legal=sum(x['native_reviewed_legal'] is True for x in ev),native_legal_unknown=sum(x['native_reviewed_legal'] is None for x in ev),native_true_same=sum(x['native_reviewed_same'] is True for x in ev),native_same_unknown=sum(x['native_reviewed_same'] is None for x in ev),calls_available=sum(b['review'] is not None for x in ev for b in x['detections']))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':main()
