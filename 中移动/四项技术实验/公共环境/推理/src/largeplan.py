"""Compute optimal contiguous pure pipeline cuts over ordered model tensors.
Count file payload, not allocated memory or runtime activation sizes.
"""
from pathlib import Path
from checkpoint import scan
from largecheck import names
import json,math,itertools as it,random
def sumseg(a,b):return [sum(a[i:j])for i,j in zip([0]+b,b+[len(a)])]
def optimize(a,k):
    # cost = max(stage bytes), with sum of squares used only to break local ties.
    # Keep an endpoint only if it leaves >=1 layer for every remaining stage.
    n=len(a);s=list(it.accumulate(a,initial=0))
    assert 1<=k<=n and min(a)>0
    last={0:(0,0,[])}
    for j in range(1,k+1):
        nextp={}
        for r in range(j,n-(k-j)+1):
            nextp[r]=min((max(x,s[r]-s[l]),y+(s[r]-s[l])**2,b+[r])for l,(x,y,b)in last.items()if l<r)
        last=nextp
    peak,_,b=last[n]
    assert peak==max(sumseg(a,b[:-1]))
    return b[:-1]
def check():
    rng=random.Random(516433);tests=0
    for n in range(2,12):
        for trial in range(5):
            a=[rng.randint(1,10000)for _ in range(n)]
            for k in range(1,n+1):
                proposed=max(sumseg(a,optimize(a,k)))
                best=min(max(sumseg(a,list(b)))for b in it.combinations(range(1,n),k-1))
                assert best==proposed;tests+=1
    return tests
def one(code):
    dest=Path('raw/inventory')
    meta=json.loads((dest/(code+'.json')).read_text())
    sizes={r['file']:r['pos']+r['head']for r in meta['shards']}
    w,_,cfg=scan(Path('models',code+'_heads'),sizes,False)
    depth=max(r['layer']for r in w if r['category']=='decoder')+1
    a=[0]*depth;first=last=0
    for v in w:
        if v['category']=='decoder':a[v['layer']]+=v['n']
        elif v['category']=='embedding':first+=v['n']
        elif v['category']in ('output','nextn','other','mtp'):last+=v['n']
        else:raise RuntimeError(v['name'])
    rec=dict(code=code,depth=depth,first=first,last=last,layers=a.copy(),total=meta['bytes'],mappings={})
    a[0]+=first;a[-1]+=last
    assert sum(a)==meta['bytes']
    cap=96*2**30*.84
    for k in set([4,8,16,math.ceil(sum(a)/cap),math.ceil(sum(a)/cap)+1]):
        s=[math.ceil(i*len(a)/k)for i in range(1,k)];b=optimize(a,k)
        x=sumseg(a,s);y=sumseg(a,b)
        assert max(y)<=max(x)and sum(x)==sum(y)==sum(a)
        rec['mappings'][k]=dict(even=s,dp=b,even_bytes=x,dp_bytes=y,ok=max(y)<=cap)
        print(code,k,len(a),round(max(x)/2**30,2),round(max(y)/2**30,2),b)
    return rec
if __name__=='__main__':
    out=dict(tests=check(),cases=[one(code)for code in names])
    Path('raw/inventory/ppplan.json').write_text(json.dumps(out,indent=1))
