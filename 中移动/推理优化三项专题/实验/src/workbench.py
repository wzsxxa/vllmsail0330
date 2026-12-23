"""Fused residual RMSNorm, graph capture, local projection and dequantization dispatch bench."""
import os,sys,json,time,random,statistics as st,gc,math
from pathlib import Path
import torch,triton
import triton.language as tl
from safetensors import safe_open
import torch.nn.functional as F
from checkpoint import scan
from time import perf_counter as now
sys.path.append(os.environ['QLAB']+'/scripts')
import lowbit

@triton.jit
def residual_norm(X,R,G,Y,Z,H:tl.constexpr,D:tl.constexpr,E:tl.constexpr):
    row=tl.program_id(0)
    k=tl.arange(0,D);ok=k<H
    i=row*H+k
    u=tl.load(X+i,ok,0.).to(tl.float32)+tl.load(R+i,ok,0.).to(tl.float32)
    gain=tl.load(G+k,ok,0.).to(tl.float32)
    t=tl.rsqrt(tl.sum(u*u,axis=0)/H+E)
    tl.store(Y+i,u*t*gain,ok)
    tl.store(Z+i,u,ok)
def emit(**kw):
    print(json.dumps(kw,separators=(',',':')),file=output)
    print(kw['item'],kw['m'],kw['mode'],round(kw.get('us',0),2),round(kw.get('rel',0),6),flush=True)
def rng(m,k):return torch.randn(m,k,dtype=torch.bfloat16,device='cuda')
def metric(y,ref):
    base=ref.float();d=y.float()-base;rel=(torch.linalg.norm(d)/torch.linalg.norm(base)).item()
    assert math.isfinite(rel)
    return {'rel':rel,'maxdiff':float(d.abs().max())}
def benchmark(func,loops=48,graph=False):
    for _ in range(5):val=func()
    torch.cuda.synchronize()
    del val;torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated()
    value=func();torch.cuda.synchronize()
    temp=torch.cuda.max_memory_allocated()-before
    del value
    capture=0.
    if graph:
        graphobj=torch.cuda.CUDAGraph()
        t=now()
        with torch.cuda.graph(graphobj):tempval=func()
        graphobj.replay();torch.cuda.synchronize()
        capture=now()-t;call=graphobj.replay
    else:call=func
    rep=[];wall=[];e1=torch.cuda.Event(enable_timing=True);e2=torch.cuda.Event(enable_timing=True)
    for k in range(10):
        torch.cuda.synchronize();a=now()
        e1.record()
        for j in range(loops):call()
        e2.record();e2.synchronize();t=now()-a
        if k>0:
            wall.append(t*1e6/loops);rep.append(e1.elapsed_time(e2)*1e3/loops)
    return dict(capture=capture,graph=graph,peak=temp,loops=loops,wall=wall,samples=rep,us=st.median(rep))
def read(layer,suffix):
    name=f'model.language_model.layers.{layer}.'+suffix
    with safe_open(root/index[name],framework='pt',device='cpu')as f:return f.get_tensor(name).cuda()
def norm():
    gamma=read(8,'input_layernorm.weight');k=gamma.numel()
    assert k==5120
    g=1.+gamma.float()
    eps=1e-6
    for m in [1,2,4,8,16,32,128,512,2048,4096]:
        x=rng(m,k);r=rng(m,k);y=torch.empty_like(x);z=torch.empty_like(x)
        def plain():
            a=x.float()+r.float()
            return (a*torch.rsqrt(a.square().mean(-1,keepdim=True)+eps)*(1.+gamma.float())).bfloat16(),a.bfloat16()
        def fold():
            a=x.float()+r.float()
            return (a*torch.rsqrt(a.square().mean(-1,keepdim=True)+eps)*g).bfloat16(),a.bfloat16()
        def fused():
            newy=torch.empty_like(x);newz=torch.empty_like(x)
            residual_norm[(m,)](x,r,g,newy,newz,k,8192,eps,num_warps=8);return newy,newz
        def reuse():
            residual_norm[(m,)](x,r,g,y,z,k,8192,eps,num_warps=8);return y,z
        gold=plain()
        for name,f in [('plain',plain),('fold',fold),('fused',fused),('reuse',reuse)]:
            a,b=f();diff=metric(a,gold[0]);assert torch.equal(b,gold[1])and diff['rel']<.003,diff
            for graph in (False,True):
                row=benchmark(f,96 if m<128 else 20 if m<2048 else 6,graph)
                emit(item='norm',m=m,k=k,mode=name,same_residual=True,**row,**diff)
        del gold
def low():
    for shape in ['gate','out','down','qkv']:
        cols=[]
        for i in [0,1,2,4]:
            if shape=='gate':w=torch.cat([read(i,'mlp.gate_proj.weight'),read(i,'mlp.up_proj.weight')])
            if shape=='down':w=read(i,'mlp.down_proj.weight')
            if shape=='qkv':w=torch.cat([read(i,'linear_attn.in_proj_qkv.weight'),read(i,'linear_attn.in_proj_z.weight')])
            if shape=='out':w=read(i,'linear_attn.out_proj.weight')
            cols.append(w)
        n,k=cols[0].shape
        enc={bits:[lowbit.encode(w,bits,k if bits==8 else 64)for w in cols]for bits in [8,4]}
        for m in (1,4,8,16,32,64,128,256,512):
            x=rng(m,k);ref=F.linear(x,cols[0])
            for method,bits in [('bf',16),('sep',8),('auto',8),('sep',4),('auto',4)]:
                def call(i):
                    if method=='bf':return F.linear(x,cols[i])
                    return lowbit.run(x,*enc[bits][i],method)
                def cycle():
                    for i in range(len(cols)):call(i)
                y=call(0);diff=metric(y,ref)
                err=metric(y,F.linear(x,lowbit.decoded(*enc[bits][0])))['rel']if bits!=16 else 0.
                row=benchmark(cycle,6 if m<64 else 3,True)
                for key in ('samples','wall'):row[key]=[x/len(cols)for x in row[key]]
                row['us']=st.median(row['samples'])
                emit(item=shape,m=m,k=k,n=n,bits=bits,mode=method,against_decoded=err,**diff,**row)
        del cols,enc
def proj():
    for tp in [1,2,4]:
        def pieces(layer,name):return read(layer,'linear_attn.'+name+'.weight').chunk(tp,0)[0].contiguous()
        pairs=[(torch.cat([pieces(i,'in_proj_qkv'),pieces(i,'in_proj_z')]),torch.cat([pieces(i,'in_proj_b'),pieces(i,'in_proj_a')]))for i in (0,1,2,4)]
        u,k=pairs[0][0].shape;v=pairs[0][1].shape[0];d=u+v
        for align in [1,128,256]:
            new=math.ceil(d/align)*align
            weights=[F.pad(torch.cat(list(p)),(0,0,0,new-d)) for p in pairs]
            for m in [1,2,3,4,8,16,32,64,128,256,512,2048]:
                x=rng(m,k)
                def both(i):
                    a,b=pairs[i];return F.linear(x,a),F.linear(x,b)
                def packed(i):
                    y=F.linear(x,weights[i])
                    return y[:,:u].contiguous(),y[:,u:d].contiguous()
                ref=both(0)
                for method,op in [('separate',both),('pack',packed)]:
                    if method=='separate'and align>1:continue
                    def cycle():
                        for i in range(len(pairs)):op(i)
                    y=op(0);a,b=[metric(left,right)for left,right in zip(y,ref)]
                    row=benchmark(cycle,8 if m<128 else 2,True)
                    for key in ('samples','wall'):row[key]=[x/len(pairs)for x in row[key]]
                    row['us']=st.median(row['samples'])
                    emit(item='inproj',tp=tp,m=m,u=u,v=v,k=k,pad=new-d,align=align,mode=method,rel=a['rel'],rel2=b['rel'],**row)
            del weights
        del pairs

if __name__=='__main__':
    root=Path(os.environ['HYBRID'])
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    torch.cuda.set_stream(torch.cuda.Stream());torch.manual_seed(90377)
    for name in sys.argv[1:]:
        with open('raw/inventory/micro_'+name+'.jsonl','x',buffering=1)as output:
            {'norm':norm,'low':low,'proj':proj}[name]()
        torch.cuda.synchronize();gc.collect();torch.cuda.empty_cache()
