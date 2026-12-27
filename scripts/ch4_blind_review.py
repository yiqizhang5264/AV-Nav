"""B: frozen requests, open-ended object naming. Only the client sees the search category."""
import argparse
from pathlib import Path
import json
import re

PROMPT="""You are a visual recognition assistant for indoor robotics. Identify the physical object indicated by the approximate box. Use visible evidence, not an inferred navigation goal. Choose the object, not the room or a nearby object.
(1) In category give its most likely specific common English noun, singular, without color or material. If unidentifiable use unknown.
(2) In features report the visible parts supporting that identification. In alternative give the strongest different possible category or none. In limitations state what is missing or ambiguous, if anything.
(3) Use evidence=sufficient only if visible features distinguish the object from its alternative. Otherwise use insufficient. Account for occlusion, truncation and viewing direction.
(4) Combine complementary evidence if multiple images are provided, without voting. Set conflict=yes only if evidence points to incompatible objects or identities. One incomplete view is not by itself a conflict.
Keep each text field under 10 English words. Poses are forward, left (metres), yaw, pitch (degrees). Boxes use pixel left, top, right, bottom."""

# Frozen before inference. Goal independent. A compound category with multiple
# possible parents, an unregistered name or an abstention is not a categorical mismatch.
VOCAB={
'chair':'chair|armchair|arm chair|dining chair|desk chair|office chair|swivel chair|rocking chair|lounge chair|accent chair|easy chair|wingback chair|wing chair|club chair|recliner|recliner chair|side chair|armrest chair|dining room chair',
'couch':'couch|sofa|loveseat|love seat|settee|sectional|sectional sofa|sectional couch|l shaped sofa|l shaped couch|two seater sofa|three seater sofa|two seat sofa|three seat sofa|sofa set',
'bed':'bed|single bed|double bed|queen bed|queen size bed|king bed|king size bed|twin bed|bunk bed|four poster bed|full size bed|platform bed',
'toilet':'toilet|toilet bowl|flush toilet|water closet|commode toilet',
'tv':'tv|television|television set|tv set|flat screen tv|flat screen television|flat panel television|flat panel tv|television screen|tv screen|lcd tv|led tv|wall mounted television|wall mounted tv|smart tv',
'potted plant':'potted plant|potted houseplant|plant in a pot|plant in pot|potted indoor plant|potted tree|potted flower|potted flowers|plant in planter',
'bench':'bench|ottoman bench|storage bench|piano bench|window seat',
'ottoman':'ottoman|footstool|footrest|foot rest|pouf|pouffe',
'table':'table|dining table|dining room table|coffee table|end table|side table|desk|console table|nightstand|bedside table',
'vase':'vase|flower vase|decorative vase|urn',
'art':'artwork|picture|picture frame|framed picture|wall art|painting|framed painting|sculpture|statue|figurine|decorative sculpture|ornament',
'other':'sink|washbasin|basin|bathtub|bidet|mirror|window|door|cabinet|dresser|wardrobe|bookcase|cupboard|box|storage box|shelf|rug|carpet|throw blanket|blanket|pillow|floor lamp|lamp|stool|bar stool|barstool|vase of flowers',
}
ALIASES={word:k for k,terms in VOCAB.items()for word in terms.split('|')}
PREFIX={'a','an','the','large','small','wood','wooden','white','black','blue','gray','grey','brown','leather','fabric','upholstered','padded','modern','beige','round','rectangular','ceramic','striped','floral','patterned','traditional','indoor','metal','metallic','plush','decorative'}
AMBIGUOUS={('chair','other'),('potted plant','other')}

def canonical(label):
    words=re.sub(r'[^a-z0-9]+',' ',label.lower()).split()
    while words:
        name=' '.join(words)
        if name in ALIASES:return ALIASES[name]
        if words[0] not in PREFIX:break
        words=words[1:]
    return None

def match(ans,target):
    if ans['evidence']!='sufficient' or ans['conflict']!='no':return 'unknown'
    category=canonical(ans['category'])
    goal=canonical(target)
    if not category or not goal:return 'unknown'
    if category==goal:return 'positive'
    if (goal,category) in AMBIGUOUS:return 'unknown'
    return 'negative'

def schema():
    fields={k:dict(type='string') for k in ('category','features','alternative','limitations')}
    fields.update(evidence=dict(type='string',enum=['sufficient','insufficient']),
                  conflict=dict(type='string',enum=['no','yes']))
    return dict(type='object',properties=fields,required=list(fields),additionalProperties=False)

def blind(source):
    # Construct a new payload. Do not feed old messages, identifiers, answers,
    # example categories, metadata strings or any outcome into the prompt.
    parts=source['messages'][0]['content']
    count=(len(parts)-1)//2
    assert count in (1,2,3) and len(parts)==1+count*2
    text=PROMPT
    if count==3:
        pairs=json.loads(parts[0]['text'].rsplit('in the other mask. ',1)[-1])
        assert 1<=len(pairs)<=3
        for pair in pairs:
            u,v=pair['views']
            assert u!=v and u in (1,2,3) and v in (1,2,3)
            text+=' Depth and mask matches between views %d and %d: %d matched 5 cm cells, %.3f agreement (lower of both directions). These are spatial cues only.'%(u,v,pair['matched_cells_min'],pair['agreement_min'])
    elif count==2:
        pairs=json.loads(parts[0]['text'].rsplit('in the other mask. ',1)[-1])
        assert len(pairs)==1 and pairs[0]['views']==[1,2]
        pair=pairs[0]
        text+=' Depth and mask matches between the two boxes: %d matched 5 cm cells, %.3f agreement (lower of both directions). These are spatial cues only.'%(pair['matched_cells_min'],pair['agreement_min'])
    out=[dict(type='text',text=text)]
    for i in range(count):
        meta=json.loads(parts[2*i+1]['text'])
        assert set(meta)=={'view','pose','bbox'} and meta['view']==i+1
        assert all(len(meta[k])==4 and all(type(n) in (int,float) for n in meta[k]) for k in ('pose','bbox'))
        img=parts[2*i+2]['image_url']['url']
        assert img.startswith('data:image/png;base64,')
        out.extend([dict(type='text',text=json.dumps(meta,allow_nan=False)),
                    dict(type='image_url',image_url=dict(url=img))])
    assert out[1:]==parts[1:]
    return dict(model=source['model'],messages=[dict(role='user',content=out)],seed=0,temperature=0,n=1,stream=False,
                max_tokens=192,chat_template_kwargs=dict(enable_thinking=False),
                response_format=dict(type='json_schema',json_schema=dict(name='object_name',strict=True,schema=schema())))

def build(w,base):
    import ch4_prompt_replay as replay
    row,raw,engine=replay.prepare_case(w,base)
    body=blind(json.loads(raw))
    # Require a bit-identical match to the previous short-prompt comparison.
    prev=list((replay.BASE/'ch4_promptv2_replay39_20261227a').glob('lane*/result_%04d.json'%row['index']))
    assert len(prev)==1
    q=replay.read(prev[0])
    assert all(q[k]==v for k,v in row.items())
    payload=replay.serialize(body)
    parts=body['messages'][0]['content']
    other=json.dumps([v['text'] for v in parts if v['type']=='text']+[body['response_format']]).lower()
    for term in ('chair','couch','toilet','tv','bed','potted plant','sofa','television'):
        assert not re.search(r'\b'+term+r'\b',other)
    row.update(previous_gate=q['gate'],previous_request=row['request_sha'],previous_answer=q['answer'],
               previous_tokens=q['tokens'],request_sha=replay.sha(payload),prompt=parts[0]['text'])
    return row,payload,engine

def judge(reply,body,target):
    from ch4_final_three import check,strict_json
    choice=reply['choices'][0]
    check(reply['model']==body['model'] and choice['finish_reason']=='stop','unfinished')
    ans=strict_json(choice['message']['content'])
    fields=schema()['properties']
    check(set(ans)==set(fields),'missing fields')
    for k,v in ans.items():
        check(isinstance(v,str) and v.strip() and v in fields[k].get('enum',[v]),'field')
    return ans,match(ans,target)

if __name__=='__main__':
    from ch4_prompt_replay import run
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--lanes',type=int,default=3)
    ap.add_argument('--lane',type=int,required=True)
    ap.add_argument('--dry-run',action='store_true')
    a=ap.parse_args()
    assert 0<=a.lane<a.lanes<=39
    run(a.out.resolve(),a.lane,a.lanes,a.dry_run,build=build,judge=judge)
