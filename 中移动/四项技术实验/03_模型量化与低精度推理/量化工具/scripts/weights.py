"""Integration for the five selected TP=1 projection shapes. CPU token IDs never enter this module."""
import os,json,time,re,torch
from pathlib import Path
import lowbit

def install():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    original=UnquantizedLinearMethod.apply

    @torch.library.custom_op('zq_lab::packed_linear',mutates_args=())
    def packed_linear(x:torch.Tensor,z:torch.Tensor,s:torch.Tensor)->torch.Tensor:
        return lowbit.run(x,z,s, 'sep' if x.numel()//z.shape[1]>64 else 'auto').view(*x.shape[:-1],s.shape[0])

    @packed_linear.register_fake
    def fake(x,z,s):
        return x.new_empty((*x.shape[:-1],s.shape[0]))

    def apply(self,layer,x,bias=None):
        if hasattr(layer,'zq_scale'):
            assert bias is None and x.dtype==torch.bfloat16
            return packed_linear(x,layer.weight,layer.zq_scale)
        return original(self,layer,x,bias)
    UnquantizedLinearMethod.apply=apply
    if os.getenv('WQ') in ('aware','fit4'):
        import aware4,adaptive
        adaptive.run=aware4.apply
        adaptive.install()
    elif os.getenv('WQ','').startswith('adapt'):
        import adaptive
        adaptive.install()
        if os.getenv('GROUP_ACT'):
            import groupmm
            groupmm.install()

def choose(mode,i,name,n,k):
    if mode in ('w8','adapt','adapt2','d8'):return 8,k
    if mode in ('w4','d4','aware'):return 4,64
    if mode in ('g32','fit4'):return 4,32
    if mode=='mix':
        if name=='mlp.gate_up_proj' and 4<=i<60:return 4,64
        return 8,k
    raise ValueError(mode)

@torch.inference_mode()
def convert(model):
    # Verify the complete module map before conversion. The BF16 checkpoint is only read.
    mode=os.environ['WQ']; records=[];todo=[]
    paths={'self_attn.qkv_proj':(14336,5120),'self_attn.o_proj':(5120,6144),
        'linear_attn.in_proj_qkvz':(16384,5120),'linear_attn.out_proj':(5120,6144),
        'mlp.gate_up_proj':(34816,5120),'mlp.down_proj':(5120,17408)}
    dense=mode in ('d4','d8')
    if dense:paths={'mlp.gate_up_proj':(37888,3584),'mlp.down_proj':(3584,18944)}
    for key,m in model.named_modules():
        match=re.search(r'layers\.(\d+)\.(.*)$',key)
        if not match or match[2] not in paths:continue
        i,name=int(match[1]),match[2]
        assert tuple(m.weight.shape)==paths[name] and m.weight.dtype==torch.bfloat16 and m.bias is None
        todo.append((i,name,m))
    assert len(todo)==(56 if dense else 256),(len(todo),[t[:2] for t in todo[:10]])
    torch.cuda.synchronize()
    t=time.perf_counter();start=torch.cuda.memory_allocated()
    groups={}
    if mode.startswith('adapt'):
        import adaptive
        cfg=adaptive.policy()
        if os.getenv('GROUP_ACT'):
            import groupmm
            groups=groupmm.policy()
            for module,(a,ng) in groups.items():
                assert cfg[module] is None
                cfg[module]=a
    if mode in ('aware','fit4'):
        import aware4
        cfg=aware4.select()
    fastcal=os.getenv('CAL_TABLE')=='1'
    if fastcal:
        from cal_table import lookup
    for i,name,m in todo:
        n,k=m.weight.shape
        b,g=choose(mode,i,name,n,k)
        if b==16:continue
        alpha=None
        if mode=='fit4':
            import refit4
            alpha=cfg[i,name]
            code,s,scale=refit4.calibrated(i,name,m.weight,alpha)
            m.register_buffer('zq_inv',scale.reciprocal(),persistent=False)
        elif mode=='aware' and cfg[i,name]>0:
            alpha=cfg[i,name]
            scale=lookup(i,name,'scale') if fastcal else aware4.get_scale(i,name,alpha)
            m.register_buffer('zq_inv',scale.reciprocal(),persistent=False)
            code,s=lowbit.encode(m.weight.float()*scale,b,g)
        elif mode.startswith('adapt') and cfg[i,name] is not None:
            alpha=cfg[i,name]
            act=lookup(i,name,'max') if fastcal else adaptive.calibrate(i,name)
            scale=adaptive.scale(act,m.weight.float(),alpha)
            m.register_buffer('zq_inv',scale.reciprocal(),persistent=False)
            code,s=lowbit.encode(m.weight.float()*scale,b,g)
        else:code,s=lowbit.encode(m.weight,b,g)
        if (i,name)in groups:m.zq_ng=groups[i,name][1]
        m.weight.data=code
        m.register_buffer("zq_scale",s,persistent=False)
        records.append(dict(i=i,name=name,n=n,k=k,b=b,g=g,code=code.nbytes,scale=s.nbytes,alpha=alpha))
        if hasattr(m,"zq_ng"):records[-1]["ng"]=m.zq_ng
    torch.cuda.synchronize()
    log=dict(mode=mode,records=records,sec=time.perf_counter()-t,start=start,end=torch.cuda.memory_allocated(),
             peak=torch.cuda.max_memory_allocated())
    print("ZQ",mode,len(records),log["sec"],log["end"],flush=True)
    (Path(os.environ["OUTDIR"])/"conversion.json").write_text(json.dumps(log,indent=1))
    torch.cuda.empty_cache()
