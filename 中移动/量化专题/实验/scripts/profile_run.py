"""Trace four decode iterations from a separate warmed, single-request run."""
import json,os,torch,gzip,collections
from pathlib import Path
from worker import LabWorker
class TraceWorker(LabWorker):
    idx=None
    def execute_model(self,scheduler_output):
        s=scheduler_output
        arm=Path(os.environ['OUTDIR'])/'arm'
        if s.scheduled_new_reqs:
            self.idx=None
            if arm.exists():
                self.idx=0
                arm.unlink()
        elif self.idx is not None:
            self.idx+=1
            assert len(s.num_scheduled_tokens)==1 and sum(s.num_scheduled_tokens.values())==1
            if self.idx==32:
                torch.cuda.synchronize()
                self.prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
                self.prof.start()
        return super().execute_model(s)
    def sample_tokens(self,grammar_output):
        rv=super().sample_tokens(grammar_output)
        if self.idx==35:
            torch.cuda.synchronize()
            self.prof.stop()
            f=Path(os.environ['Z'])/('events_'+os.environ['RUN']+'.json.gz')
            self.prof.export_chrome_trace(str(f));self.idx=None
            records=json.loads(gzip.open(f,'rt').read())['traceEvents']
            kernels=[dict(name=r["name"],start=r["ts"],us=r["dur"]) for r in records if r.get('cat')=='kernel']
            assert kernels
            with gzip.open(Path(os.environ['OUTDIR'])/'kernels.json.gz','wt') as stream:json.dump(kernels,stream)
        return rv
