"""Collect per-input-channel activation maxima on a separate run, never in timed runs."""
from pathlib import Path
import os,re,torch
def start(model):
    raw=Path(os.environ['Z'])/'raw'
    def hook(i,name):
        def snap(m,args):
            if not (raw/'switch').exists() or args[0].shape[0]<256:return
            idx,num=map(int,(raw/'switch').read_text().split())
            path=raw/f'{idx}-{i}-{name}.cal'
            if path.exists():return
            x=args[0][:num]
            torch.save(dict(amax=x.abs().amax(0).cpu(),test=x[::num//32].contiguous().cpu().clone()),path)
        return snap
    allowed={'self_attn.qkv_proj','self_attn.o_proj','linear_attn.in_proj_qkvz','linear_attn.out_proj','mlp.gate_up_proj','mlp.down_proj'}
    num=0
    for path,m in model.named_modules():
        match=re.search(r'layers\.(\d+)\.(.*)$',path)
        if not match or match[2] not in allowed:continue
        m.register_forward_pre_hook(hook(int(match[1]),match[2]));num+=1
    assert num==256
