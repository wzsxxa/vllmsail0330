"""PPU staging benchmark on the same index, devices and cached source.
Do not discard the machine's shared filesystem cache. All output paths are separate from the model.
"""
import torch,os,sys,time,random,hashlib,resource,json,statistics as st
from pathlib import Path
from checkpoint import scan
from collections import defaultdict
class Load:
    def __init__(self,code,args):
        self.root=Path(os.getenv(code,code));self.data,self.sections,self.cfg=scan(self.root)
        self.data=[r for r in self.data if r['category']not in ('mtp','vision')]
        self.vol=sum(r['n']for r in self.data)
        self.fd={f:os.open(self.root/f,os.O_RDONLY)for f in set(x['file']for x in self.data)}
        self.dense=torch.empty(self.vol,device='cuda',dtype=torch.uint8)
        self.pageable=torch.empty(args<<20,device='cpu',dtype=torch.uint8)
        self.stage=[torch.empty(args<<20,device='cpu',dtype=torch.uint8,pin_memory=True)for _ in range(2)]
        self.events=[torch.cuda.Event()for _ in range(2)]
        self.views=[memoryview(x.numpy())for x in self.stage+[self.pageable]]
        self.expected=[]
        j=0
        for x in self.data:
            key=x['file'];fd=self.fd[key]
            for at in sorted(set([0,max(0,x['n']//2-128),max(0,x['n']-256)])):
                self.expected.append((j+at,os.pread(fd,min(x['n']-at,256),x['offset']+at)))
            j+=x['n']
        self.snap=torch.tensor([i+j for i,z in self.expected for j in range(len(z))],device='cuda')
        self.expected_hash=hashlib.sha256(b''.join(z for i,z in self.expected)).hexdigest()
    def chunks(self,policy,block):
        last=None
        for x in self.data:
            if last and policy!='tensor'and last[0]==x['file'] and last[1]+last[2]==x['offset']:
                last[2]+=x['n']
            else:
                if last:yield from self.split(last,block)
                last=[x['file'],x['offset'],x['n']]
        if last:yield from self.split(last,block)
    def split(self,last,block):
        file,at,length=last
        while length:
            part=min(length,block)
            yield self.fd[file],at,part
            at+=part;length-=part
    @staticmethod
    def io():
        return {k.strip():int(v)for k,v in (x.split(':')for x in open('/proc/self/io'))}
    def run(self,policy,mb,rep):
        cuts=list(self.chunks(policy,mb<<20))
        double=policy=='double'
        use_pinned=policy!='pageable'
        j=0;wait=0.;rd=0.;tx=0.;calls=0
        # Invalidate all audited locations to avoid false passes on a repeated run.
        self.dense[self.snap]=113
        torch.cuda.synchronize()
        bef=self.io();cpu=time.process_time();start=time.perf_counter()
        for z,(f,at,n)in enumerate(cuts):
            h=z%2 if double else (0 if use_pinned else 2)
            if double and z>=2:
                a=time.perf_counter();self.events[h].synchronize();wait+=time.perf_counter()-a
            part=self.views[h][:n]
            a=time.perf_counter();left=0
            while left<n:
                got=os.preadv(f,[part[left:]],at+left)
                assert got>0;left+=got;calls+=1
            t=time.perf_counter();rd+=t-a
            source=self.stage[h]if use_pinned else self.pageable
            self.dense[j:j+n].copy_(source[:n],non_blocking=double)
            if double:self.events[h].record()
            tx+=time.perf_counter()-t;j+=n
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;c=time.process_time()-cpu;end=self.io()
        assert j==self.vol
        got=hashlib.sha256(self.dense[self.snap].cpu().numpy().tobytes()).hexdigest()
        assert got==self.expected_hash
        return dict(rep=rep,policy=policy,mb=mb,chunks=len(cuts),calls=calls,nbytes=j,sec=elapsed,wall_gbs=j/elapsed/1e9,
                sample_bytes=self.snap.numel(),verified=got,rd=rd,tx=tx,wait=wait,cpu=c,disk_delta=end['read_bytes']-bef['read_bytes'],
                gpu_peak=torch.cuda.max_memory_allocated(),staging_bytes=(2 if double else 1)*(mb<<20))
    def close(self):
        for f in self.fd.values():os.close(f)
@torch.inference_mode()
def main(code,count):
    trial=Load(code,128)
    groups=[('tensor',64),('pageable',64),('joined',64)]+[('double',b)for b in (4,16,64,128)]
    with open('raw/inventory/load_'+code.lower()+'.jsonl','x',buffering=1)as output:
        for rep in range(-1,count):
            order=groups[:]
            if rep<0:order=[('double',64)]
            else:random.Random(1857+rep).shuffle(order)
            for name,mb in order:
                row=trial.run(name,mb,rep)
                print(json.dumps(row),file=output)
                print(code,rep,name,mb,row['chunks'],round(row['wall_gbs'],3),row['disk_delta'],flush=True)
    trial.close()
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2])if len(sys.argv)>2 else 5)
