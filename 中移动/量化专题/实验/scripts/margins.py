"""First/second projection margin versus peak displacement on held-out activations."""
import torch,os,json
from weight_scan import x,w
import lowbit
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    with open('results/margin.jsonl','x') as f:
        for i in range(64):
            cases=[('d','mlp.down_proj'),('g','mlp.up_proj'),('g','mlp.gate_proj')]
            if i%4==3:cases.extend([('q','self_attn.'+n+'_proj') for n in 'qkv'])
            for key,kind in cases:
                a=w(i,kind).float();t=torch.cat([x(i,j,key) for j in range(4,8)])
                y=t@a.T;z=t@lowbit.decoded(*lowbit.encode(a,4,64)).float().T
                top=y.topk(2,dim=-1)
                err=(z-y).abs().amax(-1)
                shifted=(y.argmax(-1)!=z.argmax(-1))
                ratio=(top.values[:,0]-top.values[:,1])/(2*err+1.e-12)
                assert not ((ratio>1)&shifted).any()
                print(json.dumps(dict(layer=i,kind=kind,ratios=ratio.cpu().tolist(),changed=shifted.int().cpu().tolist())),file=f,flush=True)
if __name__=='__main__':main()
