"""Extract teacher hidden states. Keep shards local; release deterministic input IDs and manifests."""
import os,json,time,hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from itertools import groupby

@torch.inference_mode()
def main():
    start=time.time()
    src=Path('raw/train/teacher.jsonl');data=sorted([json.loads(a) for a in src.read_text().splitlines()],key=lambda x:x['i'])
    assert [a['i']for a in data]==list(range(1024))
    save=Path('models/latent');save.mkdir(exist_ok=True)
    model=AutoModelForCausalLM.from_pretrained(os.environ['DENSE'],dtype=torch.bfloat16,attn_implementation='sdpa',).to('cuda')
    model.eval()
    print('ready',time.time()-start,flush=True)
    with open('raw/train/extract.jsonl','w',buffering=1)as f:
        for k in range(0,len(data),16):
            r=data[k:k+16]
            im=[];hid=[];prev=[];truth=[];ind=[];idx=[]
            for i,obj in enumerate(r):
                x=obj['context']+obj['ids'];p=len(obj['context'])
                im.append(x)
                for j in range(p,len(x)-4):
                    hid.append((i,j-1));prev.append(x[j-3:j+1]);truth.append(x[j+1:j+5]);ind.append((obj['i'],j-p))
                    if (j-p)%16==0:idx.append(len(hid)-1)
            maxlen=max(map(len,im));inputs=[x+[0]*(maxlen-len(x)) for x in im]
            h=model.model(input_ids=torch.tensor(inputs,device='cuda'),use_cache=False,return_dict=True).last_hidden_state
            t,b=torch.tensor(hid,device='cuda').T
            h=h[t,b]
            targets=torch.tensor(prev,device='cuda')[idx,-1]
            pred=model.lm_head(h[idx]).argmax(-1)
            z=dict(hidden=h.cpu(),prev=torch.tensor(prev),truth=torch.tensor(truth),pos=torch.tensor(ind))
            torch.save(z,save/f'set{k:04}.pt')
            event=dict(k=k,n=len(prev),pos_check=len(idx),top1=int((targets==pred).sum().item()),sec=time.time()-start,peak=torch.cuda.max_memory_allocated(),hidden_hash=hashlib.sha256(z['hidden'].view(torch.uint8).numpy().tobytes()).hexdigest())
            print(json.dumps(event),file=f);print(event,flush=True)
if __name__=='__main__':main()
