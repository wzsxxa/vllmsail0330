"""Observe physical vLLM blocks in a separate diagnostic run, never in the throughput tests."""
from vllm.v1.core.sched.scheduler import Scheduler
from pathlib import Path
import json,os,time
class TraceScheduler(Scheduler):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.capture=open(Path(os.environ['PROJ3_DATA'])/'events.jsonl','x',buffering=1)
        self.step_no=0;self.prev={}
        pool=self.kv_cache_manager.block_pool
        self.write('init',capacity=pool.num_gpu_blocks,null=pool.null_block.block_id)
    def write(self,kind,**kw):
        pool=self.kv_cache_manager.block_pool
        evt=dict(kind=kind,ts=time.time(),step=self.step_no,free=pool.get_num_free_blocks(),**kw)
        print(json.dumps(evt,separators=(',',':')),file=self.capture)
    def schedule(self,*a,**kw):
        output=super().schedule(*a,**kw)
        self.step_no+=1
        for r in self.running:
            rid=r.request_id;allgroups=self.kv_cache_manager.get_blocks(rid).blocks
            ids=tuple(tuple(b.block_id if not b.is_null else None for b in row)for row in allgroups)
            if self.prev.get(rid)!=ids:
                counts=tuple(tuple(b.ref_cnt if not b.is_null else None for b in row)for row in allgroups)
                self.prev[rid]=ids
                self.write('extend',rid=rid,computed=r.num_computed_tokens,total=r.num_tokens,prompt=r.num_prompt_tokens,slots=ids,refs=counts,run=len(self.running),queue=len(self.waiting))
        return output
    def _preempt_request(self,request,*a,**kw):
        self.write('preempt',rid=request.request_id,computed=request.num_computed_tokens)
        return super()._preempt_request(request,*a,**kw)
    def _free_request_blocks(self,request,*a,**kw):
        old=self.kv_cache_manager.block_pool.get_num_free_blocks()
        out=super()._free_request_blocks(request,*a,**kw)
        self.prev.pop(request.request_id,None)
        self.write('release',rid=request.request_id,before=old,computed=request.num_computed_tokens,status=str(request.status))
        return out
