"""Diagnostic of the corrected attention interface, isolated from timing."""
import os,json,torch
from pathlib import Path
import causal
class Check(causal.LiveWorker):
    def init_device(self):
        result=super().init_device()
        self.root=Path(os.environ['PROJ3_DATA'])
        self.serial=0
        self.record=buf=torch.full((64,5),-1,dtype=torch.int32,device='cuda')
        old=causal.causal_view
        def seen(cu,lens,table,slots,n):
            idx,out,tab=old(cu,lens,table,slots,n)
            if 2<=n<=64:
                owner=idx.clamp(min=0).long()
                buf[:n,0].copy_(idx)
                buf[:n,1].copy_(out)
                buf[:n,2].copy_(lens[owner])
                buf[:n,3].copy_(cu[owner+1])
                buf[:n,4].copy_((table[owner]==tab).all(1).int())
            return idx,out,tab
        causal.causal_view=seen
        return result
    def execute_model(self,scheduler_output,*a,**kw):
        self.record.fill_(-1)
        if scheduler_output.scheduled_new_reqs:self.serial+=1
        result=super().execute_model(scheduler_output,*a,**kw)
        y=self.record.tolist()
        active=[i for i in range(64)if y[i][0]>=0]
        if active:
            mismatch=sum(y[i][1]!=y[i][2]-(y[i][3]-i-1)or not y[i][4]for i in active)
            with (self.root/'proof.jsonl').open('a')as f:print(json.dumps(dict(serial=self.serial,active=active,rows=[y[i]for i in active],mismatch=mismatch)),file=f)
            assert not mismatch
        return result
