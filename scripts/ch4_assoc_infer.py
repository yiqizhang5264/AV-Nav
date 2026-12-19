"""One live, local Qwen request. Read from stdin to avoid storing image payloads."""
from pathlib import Path
import sys,time,json,hashlib
from ch4_assoc_cpu import hf_content
from ch4_assoc_review import MODEL


def main(model,out):
    import torch,xgrammar as xgr
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    import importlib.metadata as md
    payload=sys.stdin.buffer.read()
    body=json.loads(payload)
    assert body['model']==MODEL and body['temperature']==0 and body['seed']==0
    torch.manual_seed(0)
    start=time.monotonic()
    proc=AutoProcessor.from_pretrained(model,local_files_only=True)
    net=Qwen3_5ForConditionalGeneration.from_pretrained(model,dtype=torch.bfloat16,
                                   local_files_only=True,attn_implementation='sdpa').eval()
    stops=net.generation_config.eos_token_id
    if isinstance(stops,int):stops=[stops]
    compiler=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(proc.tokenizer,
                             vocab_size=net.config.text_config.vocab_size,stop_token_ids=stops))
    grammar=compiler.compile_json_schema(body['response_format']['json_schema']['schema'])
    batch=proc.apply_chat_template([hf_content(body)],tokenize=True,add_generation_prompt=True,
                    enable_thinking=False,return_dict=True,return_tensors='pt')
    tokens=batch.input_ids.shape[1]
    print('images',batch.image_grid_thw.tolist(),'tokens',tokens,flush=True)
    class Progress:
        def __call__(self,input_ids,scores):
            count=input_ids.shape[1]-tokens
            if count%64==0:print('generated',count,flush=True)
            return scores
    ready=time.monotonic()
    with torch.inference_mode():
        gen=net.generate(**batch,max_new_tokens=body['max_tokens'],do_sample=False,use_cache=True,
                logits_processor=[xgr.contrib.hf.LogitsProcessor(grammar),Progress()])[0,tokens:].tolist()
    text=proc.tokenizer.decode(gen,skip_special_tokens=True)
    finish='stop' if set(gen).intersection(stops) else 'length'
    result=dict(request_sha=hashlib.sha256(payload).hexdigest(),model_path=str(model),backend='bf16_cpu',
        versions={k:md.version(k) for k in ['transformers','huggingface_hub','torch','xgrammar']},
        seconds=time.monotonic()-ready,setup=ready-start,completion_tokens=len(gen),input_tokens=tokens,
        reply=dict(model=MODEL,choices=[dict(finish_reason=finish,message=dict(content=text))]))
    with out.open('x') as f:json.dump(result,f,indent=1)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
