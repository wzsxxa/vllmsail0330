"""Replay the strict and revised rules over locally cached public headers.
Sources are remote sizes plus the actual byte-for-byte downloaded headers; no payload checksums are claimed.
"""
from pathlib import Path
import json,time,sys,statistics as st,math,hashlib
from collections import Counter
from checkpoint import scan,CheckError,size_mode
from largecheck import names
def investigate(code):
    dest=Path('raw/inventory')
    meta=json.loads((dest/(code+'.json')).read_text())
    sizes={r['file']:r['pos']+r['head']for r in meta['shards']}
    repo=names[code];src=Path('models',code+'_heads')
    remote=json.loads(Path('models',repo.split('/')[-1]+'.meta').read_text())['Data']['Files']
    expected={r['Path']:r['Size']for r in remote}
    assert all(expected[k]==v for k,v in sizes.items())
    old='pass'
    try:scan(src,sizes,True)
    except CheckError as e:old=str(e)
    perf=[]
    for _ in range(6):
        t=time.perf_counter();w,s,cfg=scan(src,sizes,False);perf.append((time.perf_counter()-t)*1000)
    d=Counter();v=Counter()
    for x in w:d[x['category']]+=1;v[x['category']]+=x['n']
    assert sum(v.values())==meta['bytes']
    assert sum(d.values())==meta['tensors']
    assert {i['name']:i['total']for i in s}==sizes
    dtype=meta['dtypes'];idx=meta['metadata'].get('total_size')
    mode=size_mode(dtype,idx)
    if idx is not None:
        try:size_mode(dtype,idx+1)
        except CheckError:pass
        else:raise AssertionError('incorrect total accepted')
    out=dict(seq=code,n=len(w),old=old,ok=True,types=mode,declared=idx,nextn=cfg.get('num_nextn_predict_layers',0),categories=d,volumes=v,latency_ms=perf)
    (dest/(code+'_guard.json')).write_text(json.dumps(out,indent=1))
    print(code,old,mode,d,v,round(st.median(perf[1:]),2),flush=True)
if __name__=='__main__':
    for code in sys.argv[1:]or names:investigate(code)
