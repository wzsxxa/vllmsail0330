"""Accept a new placement on a layer only when both phases improve on calibration. Never inspect test requests to set a layer's mask."""
from pathlib import Path
import json,numpy as np
root=Path('raw/mapping')
rows=[json.loads(x)for x in (root/'balance.jsonl').read_text().splitlines()]
def gap(n,split,mode):
    allp=[]
    for p in ('prefill','decode'):
        z=[x for x in rows if x['phase']==p and x['slots']==n and x['split']==split and x['mode']==mode]
        assert len(z)==30 and [x['request']for x in z]==list(range(30))
        a=np.array([r['counts']for r in z])
        allp.append(a.max(-1)/a.mean(-1)-1)
    return np.array(allp)
if __name__=='__main__':
    with (root/'select.jsonl').open('x')as f:
        for k in [2,4,8]:
            a,b=[gap(k,'cal',t)for t in ('linear','greedy')]
            mask=np.all(b.mean(1)<a.mean(1),axis=0)
            assert mask.shape==(26,)
            c,d=[gap(k,'test',t)for t in ('linear','greedy')]
            y=np.where(mask,d,c)
            obj=dict(slots=k,enabled=(np.where(mask)[0]+1).tolist(),samples=c.shape[1],base=c.mean((1,2)).tolist(),
                      all=d.mean((1,2)).tolist(),held=y.mean((1,2)).tolist(),q95=np.quantile(y,.95,axis=(1,2)).tolist(),
                      worse0=(d>c).sum((1,2)).tolist(),worse=(y>c).sum((1,2)).tolist())
            print(json.dumps(obj),file=f)
            print(k,len(obj['enabled']),obj['base'],obj['all'],obj['held'],obj['worse0'],obj['worse'])
