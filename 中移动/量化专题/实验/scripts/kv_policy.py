"""Resolve one cache precision per layer with a fixed logical byte budget.
Only the four raw formats share the G64 pair of FP16 scale arrays in this experiment.
"""
import json,statistics as st
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
r=[json.loads(l) for l in (root/'kv.jsonl').read_text().splitlines()]
layers=sorted(set(z['layer']for z in r))
def at(tr,mode,i,col='orel',fit=True):
    return st.mean(z[col] for z in r if z['layer']==i and z['tr']==tr and z['mode']==mode and (z['id']<4)==fit)
def policy():
    cost={'k4v4':272,'k4v8':400,'k8v4':400,'k8v8':528}
    def solve(budget):
        states={0:(0.,[])}
        for i in layers:
            new={}
            for mode,bytes_ in cost.items():
                e=at('raw',mode,i)
                for used,(loss,chosen) in states.items():
                    b=used+bytes_
                    if b>budget:continue
                    if b not in new or loss+e<new[b][0]:new[b]=(loss+e,chosen+[mode])
            states=new
        return min(states.values())[1]
    def test(names):
        p=dict(zip(layers,names))
        def v(col='orel',fit=False):return st.mean(at('raw',m,i,col,fit) for i,m in p.items())
        return dict(layers=p,bytes=sum(cost[m] for m in names),fit=v(fit=True),eval=v(),top1=v('top1'),cos=v('cos'))
    out={m:test([m]*16)for m in cost}
    out['pair']=test([min(['k4v8','k8v4'],key=lambda m:at('raw',m,i))for i in layers])
    for g in [304,336,368,400,432,464,496]:
        out[str(g)]=test(solve(g*len(layers)))
    return out
def sensitive():
    order=sorted(layers,key=lambda i:at('rht','all',i),reverse=True)
    out={}
    for label,protect in [('last4',layers[-4:]),('first4',layers[:4]),('ends',layers[:2]+layers[-2:])]+[(str(b),order[:b])for b in [0,1,2,3,4,6,8,12,16]]:
        def err(fit):return st.mean(at('rht','all',i,fit=fit) if i not in protect else 0. for i in layers)
        out[label]=dict(skip=protect,fit=err(True),eval=err(False),bytes=262*16+(1024-262)*len(protect))
    return out
if __name__=="__main__":
    result=dict(raw=policy(),correction=sensitive())
    assert set(result['correction']['4']['skip'])=={47,51,55,59}
    (root/'kv_policy.json').write_text(json.dumps(result,indent=1))
