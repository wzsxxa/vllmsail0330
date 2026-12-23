"""INT8 integer library matmul followed by same-order rescaling. Tested on long prefill shapes."""
import torch,triton
import triton.language as tl

@triton.jit
def _rescale(I,A,B,Y,N:tl.constexpr):
    k=tl.program_id(0)*1024+tl.arange(0,1024)
    f=tl.load(I+k).to(tl.float32)
    row=tl.load(A+k//N)
    col=tl.load(B+k%N).to(tl.float32)
    tl.store(Y+k,(f*row)*col)

def linear(q,z,a,s,y):
    m,n=y.shape
    assert m*n%1024==0 and m*n<2**31 and q.is_contiguous() and z.is_contiguous()
    result=torch._int_mm(q,z.T)
    assert result.is_contiguous() and result.shape==y.shape and result.dtype==torch.int32
    _rescale[(m*n//1024,)](result,a,s,y,n)
    return y
def eligible(m,n,k):
    return (m>=1024 and m%16==0 and m*n<2**31 and (n,k)in
           ((34816,5120),(5120,17408),(16384,5120),(5120,6144),(14336,5120)))
if __name__=='__main__':
    import adaptive,intmm,lowbit,statistics as st,json
    from micro import SHAPES
    torch.cuda.set_stream(torch.cuda.Stream());torch.manual_seed(1269)
    def test(m,n,k,f):
        x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)
        z,s=lowbit.encode(torch.randn((n,k),device='cuda',dtype=torch.bfloat16)*.012,8,k)
        inv=torch.rand(k,device='cuda')+.5
        def fn(opt):
            q=torch.empty_like(x,dtype=torch.int8);a=x.new_empty((m,),dtype=torch.float32)
            adaptive._prep[(m,)](x,inv,q,a,k,triton.next_power_of_2(k),num_warps=16)
            y=x.new_empty((m,n))
            if opt:return linear(q,z,a,s,y)
            bm,bn,bk,nw=(128,128,64,4)if n==34816 or k==17408 else(128,256,64,8)
            intmm._imm[(n//bn,triton.cdiv(m,bm))](q,z,a,s,y,m,n,k,bm,bn,bk,num_warps=nw,num_stages=3)
            return y
        a=fn(False);b=fn(True)
        eq=torch.equal(a,b)
        diff=None
        if not eq:
            diff=float((a[::9].float()-b[::9].float()).norm()/a[::9].float().norm())
        stats=dict(n=n,k=k,m=m,equal=eq,rel=diff)
        for opt,name in [(False,'fused'),(True,'native')]:
            ts=lowbit.timing(lambda:fn(opt),loops=1,repeats=5)
            stats[name]=st.median(ts)
            stats[name+'_samples']=ts
        print(json.dumps(stats),file=f,flush=True)
        print(m,n,k,eq,round(stats['fused']),round(stats['native']),flush=True)
    with open('results/vendor.jsonl','x')as f:
        for m in (1024,2048,4608,8192,16384,32768):
            for n,k in SHAPES:test(m,n,k,f)
