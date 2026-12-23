from int4_lab import lowbit,fast
import torch,ctypes,statistics
torch.cuda.set_stream(torch.cuda.Stream())
call=ctypes.CDLL('./sweep.so').decode
call.argtypes=[fast.P]*7+[ctypes.c_int]*5+[fast.P]
for n,k in fast.SPLITS:
    x=torch.randn((16,k),device='cuda',dtype=torch.bfloat16)
    inv=torch.rand((k,),device='cuda')+0.25
    bs=[fast.repack(*lowbit.encode(torch.randn((n,k),device='cuda',dtype=torch.bfloat16)*.015625,32)) for _ in range(6)]
    a=torch.empty_like(x)
    tmp=torch.empty((16*32*n,),device='cuda',dtype=torch.float32)
    y=torch.empty((16,n),device='cuda',dtype=torch.bfloat16)
    for m in (8,16):
        ref=fast.run(x[:m],*bs[-1],inv)
        for t in (1,2,4,8):
            for spl in (1,2,4,8,16,32):
                if k//32%spl or n//32*spl%t:continue
                args=[[v.data_ptr() for v in (x,inv,a,b,h,tmp,y)]+[m,n,k//32,spl,t,torch.cuda.current_stream().cuda_stream] for b,h in bs]
                assert call(*args[-1])==0
                assert float((ref.float()-y[:m].float()).norm()/ref.float().norm())<.001
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    for q in args:call(*q)
                ev=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
                for e in ev:
                    for _ in range(2):graph.replay()
                    e.record()
                torch.cuda.synchronize()
                print(n,k,m,t,spl,round(statistics.median(p.elapsed_time(u)*1000/12 for p,u in zip(ev,ev[1:])),2),flush=True)
