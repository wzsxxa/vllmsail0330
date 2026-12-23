"""Fused and materialized decode for the same 4+4 cache, including page-boundary tests."""
from pathlib import Path
import math,os,json,statistics as st
import torch
from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store as store
from vllm.v1.attention.ops.triton_turboquant_decode import triton_turboquant_decode_attention as decode,_tq_full_dequant_kv as unpack
from kv_eval import had,book,lm,u,rel
from lowbit import timing

def read(layer):
    return [t.cuda() for t in torch.load(Path(os.environ['Z'])/'raw'/f'4-{layer}-a.pt',weights_only=True)]
def one(data,n,p,seed):
    q,k,v=data
    q=q[n-1:n];k=k[:n];v=v[:n]
    r=had(seed=seed);c=book();mid=(c[:-1]+c[1:])/2
    # Odd page stride leaves guard pages between two logical blocks. Final partial page has guard bytes too.
    np=math.ceil(n/p)
    blocks=torch.arange(2*np-1,0,-2,device="cuda",dtype=torch.int32).view(1,-1)
    pos=torch.arange(n,device="cuda",dtype=torch.int32)
    slots=(blocks[0,pos//p]*p+pos%p).contiguous()
    cache=torch.full((2*np,p,4,262),91,device='cuda',dtype=torch.uint8)
    seq=torch.tensor([n],device='cuda',dtype=torch.int32)
    def write():store(k,v,cache,slots,r,mid,4,130,4)
    def last():store(k[-1:],v[-1:],cache,slots[-1:],r,mid,4,130,4)
    write()
    used=torch.zeros((2*np*p,),device="cuda",dtype=torch.bool);used[slots.long()]=True
    assert (cache.flatten(0,1)[~used]==91).all()
    z=cache.clone()
    # Empty slots must be ignored.
    store(k[:1],v[:1],cache,torch.full_like(slots[:1],-1),r,mid,4,130,4)
    assert torch.equal(z,cache)
    def fused(splits=32,nc=True):
        return decode(q,cache,blocks,seq,r.T,c,1/16,4,130,4,norm_correction=nc,PiT=r,max_num_kv_splits=splits)
    def separate():
        a=torch.empty((1,4,n,256),device='cuda',dtype=torch.float16)
        b=torch.empty_like(a)
        unpack[(n,4)](cache,blocks,c,a,b,*a.stride()[:3],*b.stride()[:3],*cache.stride()[:3],blocks.stride(0),
                     HEAD_DIM=256,BLOCK_SIZE=p,NUM_KV_HEADS=4,MSE_BYTES=128,KPS=130,VQB=4,VAL_DATA_BYTES=128,
                     MSE_BITS=4,KEY_FP8=0,BLOCK_D=256,NORM_CORRECTION=1,FP8_E4B15=1,num_warps=4)
        return a,b
    def att(q,a,b):
        x=q.view(4,6,256)
        return (((x@a[0].transpose(1,2)).float()/16).softmax(-1).to(b.dtype)@b[0]).view(1,24,256)
    def materialized():
        a,b=separate()
        return att((q.float()@r).half(),a,b).bfloat16()
    def ref():
        return att(q,k.transpose(0,1)[None,...],v.transpose(0,1)[None,...])
    def oracle(q,k,v):
        return att(q.float(),k.transpose(0,1)[None,...].float(),v.transpose(0,1)[None,...].float())
    def check():
        a,b=separate()
        expected_k=lm(k.float()@r,c)
        expected_v=u(v.float(),4,256,True)
        answer=oracle(q.float()@r,expected_k,expected_v)
        out=fused().float()
        err=rel(answer,out).item()
        prec=rel(oracle(q,k,v),out).item()
        d=dict(k_rel=rel(expected_k,a[0].transpose(0,1).float()).item(),v_rel=rel(expected_v,b[0].transpose(0,1).float()).item(),
               fused_ref=err,sep_ref=rel(answer,materialized().float()).item(),to_fp=prec,sep_fused=rel(out,materialized().float()).item())
        cache.flatten(0,1)[~used]=172
        d['poison_equal']=torch.equal(out,fused().float())
        assert d['poison_equal'] and math.isfinite(err)
        return d
    val=check();result=dict(n=n,p=p,seed=seed,**val)
    if n in (128,512,2048,4096):
        for name,call in [('store',write),('step',last),('bfref',ref),('sep',materialized),('full',separate),('f8',lambda:fused(8)),('f16',lambda:fused(16)),('f32',fused),('f64',lambda:fused(64)),('f128',lambda:fused(128))]:
            out=call()
            if name.startswith('f') and name!='full':
                result[name+'_delta']=rel(fused().float(),out.float()).item()
            ts=timing(call,loops=80 if n<=512 else 30)
            result[name]=st.median(ts)
            result[name+'_samples']=ts
    print(json.dumps(result),file=log,flush=True)
    print(n,p,round(result['fused_ref'],5),round(result.get('sep',0),1),round(result.get('f32',0),1),flush=True)
if __name__=='__main__':
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.backends.cuda.matmul.allow_tf32=False
    with open('results/paged.jsonl','x') as log:
        data=read(47)
        for p in (64,3072):
            for n in sorted(set([1,63,64,65,127,128,129,512,2048,p-1,p,p+1,4096])):
                one(data,n,p,1222)
