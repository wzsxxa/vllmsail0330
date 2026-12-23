"""Dynamic INT8 activation path for multi-row projection, per-out and per-token scales."""
import triton,torch
import triton.language as tl

@triton.jit
def _quant(X,Q,S,K:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(0)
    r=tl.arange(0,BK)
    x=tl.load(X+m*K+r,r<K,0.).to(tl.float32)
    s=tl.maximum(tl.max(tl.abs(x),0)/127.,1.e-12)
    # Nearest, half away from zero.
    q=(x/s+tl.where(x<0,-.5,.5)).to(tl.int32)
    tl.store(Q+m*K+r,q,r<K)
    tl.store(S+m,s)

@triton.jit
def _imm(X,Z,A,S,Y,M,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    m=tl.program_id(1)*BM+tl.arange(0,BM)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0,tl.int32)
    for t in range(0,K,BK):
        k=t+tl.arange(0,BK)
        x=tl.load(X+m[:,None]*K+k[None,:],m[:,None]<M,0)
        w=tl.load(Z+n[:,None]*K+k[None,:])
        acc=tl.dot(x,tl.trans(w),acc,out_dtype=tl.int32)
    a=tl.load(A+m,m<M,0.)
    s=tl.load(S+n).to(tl.float32)
    tl.store(Y+m[:,None]*N+n[None,:],acc.to(tl.float32)*a[:,None]*s[None,:],m[:,None]<M)

def call(x,z,s,params=None):
    n,k=z.shape
    m=x.numel()//k
    assert z.dtype==torch.int8 and s.shape==(n,1)
    q=torch.empty((m,k),dtype=torch.int8,device=x.device)
    a=torch.empty((m,),dtype=torch.float32,device=x.device)
    y=x.new_empty((m,n))
    _quant[(m,)](x.contiguous(),q,a,k,triton.next_power_of_2(k),num_warps=16)
    bm,bn,bk,w=params or (16,64,256,4)
    assert n%bn==k%bk==0
    _imm[(n//bn,triton.cdiv(m,bm))](q,z,a,s,y,m,n,k,bm,bn,bk,num_warps=w,num_stages=3)
    return y

if __name__=="__main__":
    import lowbit,micro,statistics,json
    torch.cuda.set_stream(torch.cuda.Stream());torch.manual_seed(1222)
    with open('results/intmm.jsonl','x') as f:
        for n,k in micro.SHAPES:
            w=[torch.randn(n,k,device='cuda',dtype=torch.bfloat16)*.015625 for _ in range(6)]
            z=[lowbit.encode(v,8,k) for v in w]
            for m in (4,16,128):
                x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)
                ref=torch.nn.functional.linear(x,w[-1]).float()
                def test(t):
                    def fn(i):
                        if t=='bf':return torch.nn.functional.linear(x,w[i])
                        if t=='a16':return lowbit.run(x,*z[i])
                        return call(x,*z[i],t)
                    def cycle():
                        for i in range(len(w)):fn(i)
                    rel=(fn(-1).float()-ref).norm()/ref.norm()
                    assert rel<.1
                    ts=[y/6 for y in lowbit.timing(cycle,loops=2,repeats=5)]
                    print(json.dumps(dict(n=n,k=k,m=m,t=t,us=statistics.median(ts),samples=ts,rel=rel.item())),file=f,flush=True)
                test("bf");test("a16")
                for bn in [32,64,128]:
                    for bk in [128,256]:
                        for nw in [2,4,8]:
                            if bn*bk>16384 and nw<4:continue
                            test((16 if m<128 else 64,bn,bk,nw))
                print(n,k,m,flush=True)
