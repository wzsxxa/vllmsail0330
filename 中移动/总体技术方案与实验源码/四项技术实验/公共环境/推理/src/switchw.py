"""Graph-safe dispatch by the actual number of rows. Uses the same packed views as cworker."""
import torch,inspect,textwrap,os,hashlib
from cworker import Fused
from vllm.v1.worker.gpu_worker import Worker
def dispatch(cls):
    fn=cls.forward_cuda
    raw=textwrap.dedent(inspect.getsource(fn))
    old='''    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)'''
    used='''    if hasattr(self, "pair_weight"):
        mixed_qkvz, ba = torch.ops.ppusched.joint_project(hidden_states,self.pair_weight,self.left_cols,self.used_cols)
    else:
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)'''
    if raw.count(old)!=1:raise RuntimeError('dispatch layout changed')
    @torch.library.custom_op('ppusched::joint_project',mutates_args=())
    def joint(x:torch.Tensor,w:torch.Tensor,left:int,used:int)->tuple[torch.Tensor,torch.Tensor]:
        if x.size(0)>64:
            return torch.nn.functional.linear(x,w[:left]),torch.nn.functional.linear(x,w[left:used])
        y=torch.nn.functional.linear(x,w)
        if x.size(0)<=1:
            return y[:,:left].clone(),y[:,left:used].clone()
        return y[:,:left].contiguous(),y[:,left:used].contiguous()
    @joint.register_fake
    def fake(x,w,left,used):
        return x.new_empty((x.size(0),left)),x.new_empty((x.size(0),used-left))
    env=fn.__globals__.copy()
    exec(compile(raw.replace(old,used),'<conditional_projection>','exec'),env)
    cls.forward_cuda=env['forward_cuda']
    return hashlib.sha256(raw.encode()).hexdigest()
class Dispatch(Fused):
    def init_device(self):
        val=Worker.init_device(self)
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as cls
        self.layer=cls;self.hash=dispatch(cls)
        return val
