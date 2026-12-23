"""Read vLLM's own per-layer expert decisions in non-streaming mode."""
from pathlib import Path
import sys,json,io,base64,hashlib
import numpy as np
import measure as m
def run():
    with (m.dest/'routing.jsonl').open('x',buffering=1)as out:
        for rep in range(12):
            for style in ('report','code','math','json','copy'):
                p=m.prom(('routing',rep,style),512,style)
                data=m.post('/v1/completions',dict(prompt=p,temperature=0,max_tokens=129,ignore_eos=True,return_token_ids=True)).json()['choices'][0]
                raw=base64.b64decode(data['routed_experts'])
                e=np.load(io.BytesIO(raw),allow_pickle=False)
                if not rep:print(e.shape,e.dtype,e[0,0],e.min(),e.max(),flush=True)
                if e.shape[1]==27:e=e[:,1:,:]
                assert e.shape==(640,26,6)and e.min()>=0 and e.max()<64
                assert (np.diff(np.sort(e,axis=-1),axis=-1)>0).all()
                table=e.astype(np.uint8)
                name=style+'%02d'%rep
                np.savez_compressed(m.dest/(name+'.npz'),routes=table)
                row=dict(phase='calibration'if rep<6 else 'test',rep=rep,style=style,n=129,s=512,key=name,q=m.sha(p),a=m.sha(data['token_ids']),record=hashlib.sha256(table.tobytes()).hexdigest())
                print(json.dumps(row),file=out)
if __name__=='__main__':m.boot(sys.argv[1]);run()
