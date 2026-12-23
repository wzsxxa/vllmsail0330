"""Rotating matrices. First run tunes M=1, second run evaluates the selected configuration."""
import sys,os,json,statistics as st
import torch,lowbit
SHAPES=[(34816,5120),(5120,17408),(16384,5120),(5120,6144),(14336,5120)]
def check(n,k):
    weights=[torch.randn((n,k),device='cuda',dtype=torch.bfloat16)*.015625 for _ in range(6)]
    for bits,g in [(8,k),(4,128),(4,64)]:
        z=[lowbit.encode(w,bits,g) for w in weights]
        decoded=lowbit.decoded(*z[-1])
        for m in ([1] if mode=='sweep' else [1,4,16,128,512]):
            if mode!='sweep' and bits==4 and g==128 and m>1:continue
            x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)
            ref=x.float()@decoded.float().T
            def test(name,t=None):
                if name=='bf':fn=lambda i:torch.nn.functional.linear(x,weights[i])
                else:fn=lambda i:lowbit.run(x,*z[i],name,t)
                def cycle():
                    for i in range(len(weights)):fn(i)
                got=fn(-1).float()
                err=(got-ref).norm()/ref.norm()
                if name!='bf':assert err<.012,(n,k,m,bits,name,t,err)
                ts=[u/len(weights) for u in lowbit.timing(cycle,loops=3 if m<32 else 1)]
                print(json.dumps(dict(n=n,k=k,m=m,bits=bits,g=g,mode=name,t=t,rel=float(err) if name!='bf' else None,us=st.median(ts),times=ts)),flush=True)
            test('bf');test('sep')
            if mode=='sweep':
                for warp in [4,8,16]:
                    for perm in [1,32,64,128,256]:
                        test("auto",(perm,1024,warp))
            else:test("auto")
if __name__=="__main__":
    mode=sys.argv[1]
    torch.cuda.set_stream(torch.cuda.Stream());torch.manual_seed(816)
    for n,k in SHAPES:check(n,k)
