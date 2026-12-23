"""Block proposer using a parallel backbone, conditional Markov logits and prefix filtering.
The compact head is trained locally, independent of any external DSpark checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import os
from math import sqrt

class Block(nn.Module):
    def __init__(self,v=3072,d=384,h=3584,rank=80,k=4,variant='markov'):
        super().__init__();self.variant=variant;self.k=k;self.v=v
        self.h_norm=nn.LayerNorm(h,elementwise_affine=False)
        self.hproj=nn.Linear(h,d)
        self.hist=nn.Embedding(v,d//4)
        self.inp=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,d),nn.SiLU())
        self.trunk=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
        self.positions=nn.Linear(d,k*d)
        self.ffn=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))
        self.logits=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,v))
        if variant!='plain':
            self.left=nn.Embedding(v,rank)
            self.right=nn.Linear(rank,v,bias=False)
    def forward(self,h,x):
        hx=self.hproj(self.h_norm(h))
        if self.variant=='token':hx=hx*0
        p=self.hist(x).flatten(1)
        u=self.inp(torch.cat([p,hx],1))
        u=u+self.trunk(u)
        slots=u[:,None,:]+self.positions(u).view(u.size(0),self.k,-1)
        return self.logits(slots+self.ffn(slots))
    def teacher(self,h,x,y):
        scores=self(h,x)
        if self.variant!='plain':
            context=torch.cat([x[:,-1:],y[:,:-1]],1)
            scores=scores+self.right(self.left(context))
        return scores
    def greedy(self,h,x,weight=1.,temp=1.,transition=None):
        scores=self(h,x)
        out=[];p=[];last=x[:,-1]
        for j,z in enumerate(scores.unbind(1)):
            if self.variant!='plain' and weight!=0:
                change=transition[last] if transition is not None else self.right(self.left(last))
                z=z+weight*change
            # UNK is never submitted as a draft. Its mass remains in the confidence.
            prob=(z.float()/temp).softmax(-1)
            val,last=prob[:,1:].max(-1);last=last+1
            out.append(last);p.append(val)
        return torch.stack(out,1),torch.stack(p,1)

def plug():
    # Instantiate this worker-local extension only when the custom proposer is selected.
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    old=GPUModelRunner.propose_draft_token_ids
    if getattr(old,'has_block',False):return
    def wrapper(self,*a,**kw):
        if isinstance(self.drafter,Custom):
            self.drafter.hidden=a[4] if len(a)>=5 else kw['sample_hidden_states']
            meta=a[6] if len(a)>=7 else kw['spec_decode_metadata']
            self.drafter.counts=meta.num_draft_tokens if meta is not None else None
        try:return old(self,*a,**kw)
        finally:
            if isinstance(self.drafter,Custom):self.drafter.hidden=None
    wrapper.has_block=True
    GPUModelRunner.propose_draft_token_ids=wrapper

class Custom:
    def __init__(self,vllm_config):
        plug()
        root=Path(os.environ['T'])
        method=os.getenv('BLOCK_VARIANT','markov')
        path=root/'models'/('block_'+method+'.pt')
        saved=torch.load(path,map_location='cpu',weights_only=True)
        self.cfg=saved['cfg']
        self.model=Block(**self.cfg);self.model.load_state_dict(saved['params'])
        self.model.to('cuda',dtype=torch.bfloat16).eval()
        self.maxk=vllm_config.speculative_config.num_speculative_tokens
        assert self.maxk<=self.model.k
        self.map=saved['mapping'].numpy()
        self.toid=saved['vocab'].tolist()
        self.tau=float(os.environ.get('BLOCK_TAU','0'))
        self.temp=float(os.getenv('BLOCK_TEMP','1'))
        self.step=0
        self.trans=None
        if method!='plain':
            with torch.no_grad():
                self.trans=self.model.right(self.model.left.weight).contiguous()
        print('block_loaded',self.cfg,method,self.maxk,self.tau,self.temp,flush=True)
    @torch.inference_mode()
    def propose(self,sampled_token_ids,num_tokens_no_spec,token_ids_cpu,**kw):
        import numpy as np
        assert self.hidden is not None
        n=len(sampled_token_ids)
        ret=[[]for _ in range(n)]
        counts=self.counts or [0]*n
        assert len(counts)==n and sum(counts)+n==len(self.hidden)
        at=0;idx=[];rows=[];prev=[]
        for i,(c,x)in enumerate(zip(counts,sampled_token_ids)):
            if x and num_tokens_no_spec[i]>=4:
                e=int(num_tokens_no_spec[i]);p=token_ids_cpu[i,e-4:e]
                assert int(p[-1])==int(x[-1])
                idx.append(at+len(x)-1);rows.append(i);prev.append(self.map[p])
            at+=c+1
        if not prev:return ret
        h=self.hidden[idx[0]:idx[0]+1] if len(idx)==1 else self.hidden[idx]
        ctx=torch.as_tensor(np.asarray(prev),device=h.device)
        pred,prob=self.model.greedy(h,ctx,transition=self.trans,temp=self.temp)
        both=torch.cat([pred.float(),prob],1).tolist()
        for i,v in zip(rows,both):
            conf=1.
            for j in range(self.maxk):
                conf*=v[j+self.model.k]
                if conf<self.tau*(1 if n<8 else 1.5):break
                ret[i].append(self.toid[int(v[j])])
        self.step+=1
        if self.step in (1,2,8,32,128,1024,8192):
            print('block_proposed',self.step,n,sum(map(len,ret)),flush=True)
        return ret
