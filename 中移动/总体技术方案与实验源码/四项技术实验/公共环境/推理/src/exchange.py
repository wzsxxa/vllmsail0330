"""Map both observed routes to original expert labels. Save counts, never assume logit equality."""
from pathlib import Path
import json,numpy as np,hashlib,sys
raw=Path('raw')
def array(tag,x):
    w=np.load(raw/tag/(x['key']+'.npz'),allow_pickle=False)['routes']
    assert w.shape==(640,26,6) and hashlib.sha256(w.tobytes()).hexdigest()==x['record']
    return w
def compare(t,u,target):
    p=json.loads((raw/'mapping/permutation2.json').read_text())
    inv=np.argsort([p[str(j)]for j in range(1,27)],axis=1)
    data=[list(map(json.loads,(raw/r/'routing.jsonl').read_text().splitlines()))for r in [t,u]]
    assert all(len(y)==60 for y in data)
    with (raw/'mapping'/(target+'.jsonl')).open('w')as out:
        for a,b in zip(*data):
            assert a['q']==b['q'] and a['key']==b['key']
            v,w=array(t,a),array(u,b)
            same=inv[np.arange(26)[None,:,None],w]
            assert same.shape==v.shape
            exact=(v==same).all(-1)
            eq=(np.sort(v,axis=-1)==np.sort(same,axis=-1)).all(-1)
            for name,idx in [('prefill',slice(512)),('decode',slice(512,None))]:
                for layer in range(26):
                    y=eq[idx,layer];z=exact[idx,layer]
                    print(json.dumps(dict(k=a['key'],q=a['q'],style=a['style'],split=a['phase'],phase=name,layer=layer+1,n=len(y),equal=int(y.sum()),ordered=int(z.sum()),answer=a['a']==b['a'])),file=out)
if __name__=='__main__':compare(*sys.argv[1:])
