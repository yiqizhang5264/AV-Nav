"""Run all four arms locally on the same BF16 CPU backend if there is no free GPU."""
import argparse,base64,io,json,time,importlib.metadata as md
from pathlib import Path
from PIL import Image
from ch4_assoc_review import prepare,variant,parse,sha,MODEL,ARMS


def hf_content(body):
    result=[]
    for part in body['messages'][0]['content']:
        if part['type']=='text':
            result.append(part)
        else:
            image=Image.open(io.BytesIO(base64.b64decode(part['image_url']['url'].split(',')[1])))
            result.append(dict(type='image',image=image.convert('RGB')))
    return [dict(role='user',content=result)]


def run(p):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration,AutoProcessor
    import xgrammar as xgr
    p.out.mkdir(exist_ok=False)
    torch.manual_seed(0)
    path=json.loads((p.pose/'qwen05/plan.json').read_bytes())['ports']['qwen']['model']
    meta=dict(model=path,versions={k:md.version(k) for k in ['transformers','huggingface_hub','torch','xgrammar']},
              dtype='bfloat16',threads=torch.get_num_threads(),arms=list(ARMS),backend='cpu')
    print(meta,flush=True)
    (p.out/'environment.json').write_text(json.dumps(meta,indent=2))
    proc=AutoProcessor.from_pretrained(path,local_files_only=True)
    proc.tokenizer.padding_side='left'
    model=Qwen3_5ForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                                         attn_implementation='sdpa').eval()
    eos=model.generation_config.eos_token_id
    stops=[eos] if isinstance(eos,int) else eos
    grammar=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(proc.tokenizer,
                          vocab_size=model.config.text_config.vocab_size,stop_token_ids=stops))
    for case,prev in [('09','05'),('05','03')]:
        g,org,head=prepare(p.pose/('probe'+case),p.inputs/('cap'+case),p.pose/('qwen'+prev)/'review.json')
        (p.out/(case+'_inputs.json')).write_text(json.dumps(dict(head,geometry=g),indent=1))
        if g['status']!='linked':
            print(case,'abstain',flush=True)
            continue
        payloads=[variant(org,k,g) for k in ARMS]
        grammars=[grammar.compile_json_schema(b['response_format']['json_schema']['schema']) for b in payloads]
        inputs=proc.apply_chat_template([hf_content(b) for b in payloads],tokenize=True,add_generation_prompt=True,
                    enable_thinking=False,return_dict=True,return_tensors='pt',padding=True)
        print(case,'start',inputs.input_ids.size(),inputs.image_grid_thw.tolist(),flush=True)
        start=time.monotonic()
        with torch.inference_mode():
            outputs=model.generate(**inputs,max_new_tokens=1024,do_sample=False,use_cache=True,
                        logits_processor=[xgr.contrib.hf.LogitsProcessor(grammars)])
        elapsed=time.monotonic()-start
        for arm,body,row in zip(ARMS,payloads,outputs):
            gen=row[inputs.input_ids.shape[1]:].tolist()
            text=proc.tokenizer.decode(gen,skip_special_tokens=True)
            finish='stop' if set(gen).intersection(stops) else 'length'
            reply=dict(model=MODEL,choices=[dict(finish_reason=finish,message=dict(content=text))])
            record=dict(case=case,arm=arm,request_sha=sha(json.dumps(body,allow_nan=False).encode()),
                        seconds_per_batch=elapsed,reply=reply,prompt=body['messages'][0]['content'][0]['text'],
                        schema=body['response_format'])
            try:
                record['answer'],record['verdict']=parse(reply,body)
            except Exception as exc:
                record['error']=str(exc)
            (p.out/(case+'_'+arm+'.json')).write_text(json.dumps(record,indent=1))
            print(case,arm,round(elapsed,2),record.get('verdict'),text[:135],flush=True)


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    for name in ('pose','inputs','out'):
        cmd.add_argument(name,type=Path)
    run(cmd.parse_args())
