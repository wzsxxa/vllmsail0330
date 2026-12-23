"""Generate one attention row per verification position from live device metadata.
Applies only to the tested AoS 256-D 4/4 layout; the existing prefill for long chunks is unchanged.
"""
import os,json,math,sys
import torch,triton
import triton.language as tl

@triton.jit
def _view(CU, L, Tab, Slots, Owners, Out, Tables, ST, NC:tl.constexpr,R:tl.constexpr,B:tl.constexpr,C:tl.constexpr):
    j=tl.program_id(0)
    rr=tl.arange(0,B)
    start=tl.load(CU+rr,rr<R,2147483647)
    stop=tl.load(CU+rr+1,rr<R,2147483647)
    member=(rr<R)&(start<=j)&(stop>j)
    req=tl.max(tl.where(member,rr,0),axis=0)
    end=tl.max(tl.where(member,stop,0),axis=0)
    length=tl.load(L+req)-(end-j-1)
    slot=tl.load(Slots+j)
    ok=(end>j)&(slot>=0)&(length>0)
    tl.store(Owners+j,tl.where(ok,req,-1))
    tl.store(Out+j,tl.where(ok,length,0))
    ci=tl.arange(0,C)
    ids=tl.load(Tab+ST*req+ci,(ci<NC)&ok,0)
    tl.store(Tables+NC*j+ci,ids,ci<NC)
def causal_view(cu,lens,table,slots,n):
    cnt=cu.shape[0]-1
    cols=table.shape[1]
    assert 0<cnt<=min(lens.size(0),table.size(0)) and slots.numel()>=n
    assert table.stride(-1)==1 and cu.stride(-1)==lens.stride(-1)==slots.stride(-1)==1
    idx=lens.new_empty(n);out=lens.new_empty(n);tab=table.new_empty((n,cols))
    _view[(n,)](cu,lens,table,slots,idx,out,tab,table.stride(0),cols,cnt,triton.next_power_of_2(cnt),triton.next_power_of_2(cols),num_warps=1)
    return idx,out,tab

def install():
    from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionImpl as TQ
    from fastkv import fast
    saved=TQ.forward;count=[0]
    def checked(self,layer,query,key,value,kv_cache,attn_metadata,output=None,output_scale=None,output_block_scale=None):
        a=attn_metadata
        if a is None or a.num_actual_tokens<=0 or a.max_query_len>8:
            return saved(self,layer,query,key,value,kv_cache,a,output,output_scale,output_block_scale)
        if self._soa_store or self.head_size!=256 or self.num_heads!=24:raise RuntimeError('unexpected attention shape')
        n=a.num_actual_tokens
        q=query[:n].view(n,self.num_heads,self.head_size)
        self._ensure_on_device(layer,query.device)
        if not hasattr(layer,'zq_sign'):
            layer.zq_sign=(layer._tq_PiT[:,0].float()*16).contiguous()
        cache=kv_cache.transpose(1,2).view(torch.uint8)
        owner,lens,tab=causal_view(a.query_start_loc,a.seq_lens,a.block_table,a.slot_mapping,n)
        if count[0]<3:
            print('live_query_view',n,a.seq_lens.shape,a.query_start_loc.shape,a.max_query_len,a.is_prefill,flush=True)
            count[0]+=1
        v=fast(q,cache,tab,lens,layer.zq_sign,layer._tq_centroids,64 if n==1 else 32 if n<=4 else 16,4,1,32)
        v.masked_fill_((owner<0)[:,None,None],0.)
        if output is None:output=query.new_zeros((query.shape[0],self.num_heads*self.head_size))
        output[:n].copy_(v.view_as(output[:n]))
        return output
    TQ.forward=checked

if __name__!='__main__':
    from worker import LabWorker
    class LiveWorker(LabWorker):
        def init_device(self):
            y=super().init_device();install();return y
else:
    import random
    from pathlib import Path
    rng=random.Random(213);rows=[]
    torch.cuda.set_stream(torch.cuda.Stream())
    for batch in [1,2,4,7,8,16]:
        for maxn in [1,2,3,4,8]:
            n=batch*maxn
            a=torch.zeros(batch+1,device='cuda',dtype=torch.int32)
            b=torch.zeros(batch,device='cuda',dtype=torch.int32)
            c=torch.arange(batch*11,device='cuda',dtype=torch.int32).view(batch,11)[:,:9]
            p=torch.zeros(n,device='cuda',dtype=torch.long)
            for _ in range(3):causal_view(a,b,c,p,n)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):ix,lens,tab=causal_view(a,b,c,p,n)
            for rep in range(20):
                count=[maxn if rep==0 else rng.randrange(0,maxn+1) for j in range(batch)]
                old=[rng.choice([0,12,2047,3102,3103,3104,6207,8190,20563])for _ in count]
                owner=[];expected=[];cuts=[0]
                for j,q in enumerate(count):
                    cuts.append(q+cuts[-1]);owner.extend([j]*q)
                    expected.extend(range(old[j]+1,old[j]+q+1))
                valid=len(expected)
                a.copy_(torch.tensor(cuts));b.copy_(torch.tensor([k+l for k,l in zip(count,old)]))
                p[:valid].fill_(1);p[valid:].fill_(-1)
                answer=(owner+[-1]*(n-valid),expected+[0]*(n-valid))
                graph.replay()
                assert ix.tolist()==answer[0] and lens.tolist()==answer[1]
                assert tab.tolist()==[list(range(o*11,o*11+9))if o>=0 else [0]*9 for o in answer[0]]
                rows.append(dict(batch=batch,maxn=maxn,rep=rep,q=count,history=old,expected=expected,valid=valid,pad=n-valid,match=True))
    Path('raw/inventory/causal.jsonl').write_text(''.join(json.dumps(y)+'\n'for y in rows))
    print(len(rows),'passed')
