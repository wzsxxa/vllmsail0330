"""Short worker-side event windows. Used only for diagnostics, separate from service benchmarks."""
import os,sys,json,gzip,torch,time
from pathlib import Path
from vllm.v1.worker.gpu_worker import Worker
from cworker import Fused
from time import perf_counter as clock
class Trace(Fused if os.environ.get('PROJ3_FUSE') else Worker):
    def init_device(self):
        val=super().init_device()
        self.logroot=Path(os.environ['PROJ3_DATA']);self.seq=0;self.idx=-1
        self.active=False;self.table=[];self.profile=None
        return val
    def load_model(self,**kw):
        ans=super().load_model(**kw)
        target=self.model_runner
        if hasattr(target,'propose_draft_token_ids'):
            key='propose_draft_token_ids'
        elif getattr(target,'speculator',None) is not None and hasattr(target.speculator,'propose'):
            target=target.speculator;key='propose'
        else:return ans
        old=getattr(target,key)
        def propose(*a,**k):
            if not self.active:return old(*a,**k)
            self.entry['p0']=self.record()
            y=old(*a,**k)
            self.entry['p1']=self.record()
            return y
        setattr(target,key,propose)
        return ans
    def record(self):
        q=torch.cuda.Event(enable_timing=True);q.record()
        return q,clock()
    def execute_model(self,scheduler_output,*a,**kw):
        if scheduler_output.scheduled_new_reqs:
            self.seq+=1;self.idx=0;self.table=[]
        else:self.idx+=1
        self.active=5<=self.idx<29
        if self.seq==int(os.getenv('TRACE_SEQ','2')) and self.idx==30 and self.rank==0:
            torch.cuda.synchronize()
            self.profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
            self.profile.start()
        if self.active:
            self.entry=dict(seq=self.seq,step=self.idx,sizes=list(scheduler_output.num_scheduled_tokens.values()),a=self.record())
        result=super().execute_model(scheduler_output,*a,**kw)
        if self.active:self.entry['b']=self.record()
        return result
    def sample_tokens(self,*a,**kw):
        if self.active:self.entry['c']=self.record()
        result=super().sample_tokens(*a,**kw)
        if self.active:
            self.entry['d']=self.record();self.table.append(self.entry)
            if self.idx==28:
                torch.cuda.synchronize()
                with (self.logroot/f'steps_{self.rank}.jsonl').open('a')as f:
                    for r in self.table:
                        v={k:r[k]for k in ['seq','step','sizes']}
                        for q,b,c in [('model','a','b'),('gap','b','c'),('sample','c','d'),('draft','p0','p1'),('entire','a','d')]:
                            if b in r and c in r:
                                v[q+'_ms']=r[b][0].elapsed_time(r[c][0])
                                v[q+'_wall_ms']=(r[c][1]-r[b][1])*1000
                        print(json.dumps(v,separators=(',',':')),file=f)
                self.table=[]
        if self.idx==33 and self.profile is not None:
            torch.cuda.synchronize();self.profile.stop()
            p=self.logroot/'window.json.gz'
            self.profile.export_chrome_trace(str(p));self.profile=None
            trace=json.loads(gzip.open(p,'rt').read())['traceEvents']
            kept=[dict(name=e['name'],us=e['dur'],start=e['ts'],stream=e.get('args',{}).get('stream'),cat=e['cat'])for e in trace if e.get('cat')in ('kernel','gpu_memcpy','gpu_memset')]
            with gzip.open(self.logroot/'kernels.json.gz','wt')as f:json.dump(kept,f,separators=(',',':'))
            print('trace records',len(kept),flush=True)
        return result
