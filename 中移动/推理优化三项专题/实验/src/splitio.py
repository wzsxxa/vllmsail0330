"""Rank-local sharded acquisition on the PPUs. All buffers are compared byte for byte.
This benchmark measures partition and transfer; it does not replace the serving engine's loader.
"""
import sys,os,hashlib,json,struct,mmap,tempfile,time,random,subprocess,statistics as st
from pathlib import Path
from checkpoint import scan,assign,classify,size
from time import perf_counter as now
def stage_rows(recipe,depth,pp,stage):
    def include(r):
        if r['category'] in ('vision','mtp'):return False
        if r['category']=='decoder':return r['layer']*pp//depth==stage
        if r['category']=='embedding':return stage==0
        return stage==pp-1
    return [x for x in recipe if include(x)]
def shard(x,row,tp,rank):
    import torch
    mode=classify(row)
    if mode=='replica' or tp==1:return x
    axis=int(mode=='input')
    if row['name'].endswith(('.in_proj_qkv.weight','.conv1d.weight')):
        assert x.shape[0]==10240
        return torch.cat([v.chunk(tp,0)[rank]for v in x.split([2048,2048,6144],dim=0)],dim=0)
    return x.chunk(tp,axis)[rank]
def stats():
    d={}
    for line in open('/proc/self/io'):
        k,v=line.split(':');d[k]=int(v)
    return d['read_bytes'],d['write_bytes']
def measure(name,cards,tp,pp,loc,total_iter,part):
    import torch
    torch.set_num_threads(3);torch.cuda.set_device(0);torch.cuda.init()
    rank=loc%tp;stage=loc//tp
    out=Path('raw/split')/name;root=Path(os.environ['HYBRID'])
    rec,_,tc=scan(root);depth=tc['num_hidden_layers']
    groups=stage_rows(rec,depth,pp,stage)
    if part:groups=[r for r in groups if r['category']=='decoder'and r['layer']%(depth//pp)<part]
    logical=0;plan=[];mappings={}
    counts={}
    for row in groups:
        key=row['file']
        if key not in mappings:
            with (root/key).open('rb')as file:mappings[key]=mmap.mmap(file.fileno(),0,access=mmap.ACCESS_COPY)
        t=torch.frombuffer(mappings[key],dtype=torch.uint8,count=row['n'],offset=row['offset']).reshape(*row['shape'],size[row['dtype']])
        width=row['n']//(1 if classify(row)=='replica'else tp)
        plan.append((row,t,width,logical));logical+=width
        counts[classify(row)]=counts.get(classify(row),0)+width
    if not part:assert logical==assign(rec,tp,pp,depth)[loc]['logical']
    full=sum(x['n']for x in groups)
    block=64<<20
    buf=torch.empty(block,dtype=torch.uint8,pin_memory=True)
    backing=memoryview(buf.numpy())
    dst=torch.empty(logical,device='cuda',dtype=torch.uint8)
    check=torch.empty_like(dst)
    fd=tempfile.TemporaryFile(dir='models')
    def prebuild():
        for row,t,n,pos in plan:
            data=shard(t,row,tp,rank).contiguous()
            assert data.numel()==n
            view=memoryview(data.numpy()).cast('B')
            assert fd.write(view)==n
        fd.flush();os.fsync(fd.fileno())
        assert fd.tell()==logical
    def direct():
        for row,t,n,pos in plan:
            all_data=t.cuda()
            subset=shard(all_data,row,tp,rank)
            dst[pos:pos+n].view(subset.shape).copy_(subset)
            del all_data,subset
    def host():
        for row,t,n,pos in plan:
            match=shard(t,row,tp,rank).contiguous()
            dst[pos:pos+n].copy_(match.view(-1))
    def cached():
        for i in range(0,logical,block):
            n=min(block,logical-i)
            more=0
            while more<n:
                amt=os.preadv(fd.fileno(),[backing[more:n]],i+more)
                if amt<=0:raise RuntimeError('short read')
                more+=amt
            dst[i:i+n].copy_(buf[:n])
    def barrier(tag):
        (out/f'sync{tag}_{loc}').touch()
        end=now()+1200
        while len(list(out.glob(f'sync{tag}_*')))<len(cards):
            if now()>end:raise TimeoutError(tag)
            time.sleep(.002)
    with (out/f'rt{loc}.jsonl').open('x',buffering=1)as log:
        def trial(code,r,j):
            operation=dict(prebuild=prebuild,direct=direct,host=host,cached=cached)[code]
            dst.fill_(17);torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            overhead=torch.cuda.memory_allocated()
            barrier(f'{r}_{j}_a')
            io=stats();cpu=time.process_time();start=now()
            operation();torch.cuda.synchronize()
            stop=now();ctime=time.process_time()-cpu
            peak=torch.cuda.max_memory_allocated()-overhead
            rd,wr=stats()
            barrier(f'{r}_{j}_z')
            if code=='direct'and r==-1:check.copy_(dst)
            equal=None if code=='prebuild'else bool(torch.equal(dst,check))
            if equal is False:raise RuntimeError('partition mismatch')
            signature=None if equal is None else hashlib.sha256(dst[::1048573].cpu().numpy().tobytes()).hexdigest()
            res=dict(name=name,cards=cards,tp=tp,pp=pp,rank=rank,stage=stage,worker=loc,code=code,part=part,rep=r,order=j,start=start,stop=stop,sec=stop-start,
                 nfiles=len(mappings),ntensors=len(plan),input_bytes=full,local_bytes=logical,directions=counts,peak_extra=peak,read=rd-io[0],write=wr-io[1],
                 equal=equal,sample_hash=signature,cpu=ctime,transfer=0 if code=='prebuild'else full if code=='direct'else logical)
            print(json.dumps(res),file=log)
            print(name,loc,r,j,code,round(stop-start,3),equal,flush=True)
        for j,code in enumerate(('direct','prebuild','host','cached')):trial(code,-1,j)
        for r in range(total_iter):
            order=['direct','host','cached'];random.Random(5001+r).shuffle(order)
            for j,code in enumerate(order):trial(code,r,j)
    fd.close()
if __name__=='__main__':
    name=sys.argv[1];cards=list(map(int,sys.argv[2].split(',')));tp=int(sys.argv[3]);pp=int(sys.argv[4])
    assert len(set(cards))==tp*pp==len(cards)
    if len(sys.argv)==7:
        out=Path('raw/split')/name;out.mkdir(exist_ok=False,parents=True)
        children=[subprocess.Popen([sys.executable,*sys.argv,str(i)],env={**os.environ,'CUDA_VISIBLE_DEVICES':str(card)}) for i,card in enumerate(cards)]
        while any(p.poll()is None for p in children):
            if any(p.poll()not in (0,None)for p in children):
                for p in children:
                    if p.poll()is None:p.terminate()
                break
            time.sleep(1)
        codes=[p.wait()for p in children]
        if any(codes):raise RuntimeError(codes)
        for p in out.glob('sync*'):p.unlink()
    else:measure(name,cards,tp,pp,int(sys.argv[7]),int(sys.argv[5]),int(sys.argv[6]))
