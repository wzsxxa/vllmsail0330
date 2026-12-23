"""Compare post-load full-attention projection slices to independent checkpoint byte ranges."""
from pathlib import Path
from collections import Counter
import sys,os,json,re,hashlib,math
from checkpoint import scan,size
src=Path(os.environ['HYBRID']);rec,_,cfg=scan(src)
def verify(name):
    root=Path('raw',name);out=Path('raw/inventory',name+'_check.json')
    md=[json.loads(p.read_text())for p in sorted(root.glob('layout_*.json'))]
    tp=len(md)
    assert sorted(v['rank']for v in md)==list(range(tp))and all(x['tp']==tp for x in md)
    weight={r['name'].split('layers.')[-1]:r for r in rec if r['category']=='decoder'and '.self_attn.' in r['name']}
    same=miss=bad=0;checked=wrong_bytes=0
    seen={};actual={};fail=[];wrong=[];types=Counter()
    dig=lambda b:hashlib.sha256(b).hexdigest()
    for v in md:
        i=v['rank']
        for z in v['rows']:
            if 'digests' not in z:continue
            layer=int(re.search(r'layers\.(\d+)',z['name'])[1])
            for component,want in zip('qkv',z['digests']):
                r=weight[f'{layer}.self_attn.{component}_proj.weight']
                units=r['shape'][0] if component=='q' else cfg['num_key_value_heads']
                parts=min(tp,units);idx=i*parts//tp
                assert r['n']%parts==0
                length=r['n']//parts
                with (src/r['file']).open('rb')as f:
                    f.seek(r['offset']+idx*length);val=f.read(length)
                assert len(val)==length
                equal=dig(val)==want
                if not equal:fail.append((i,layer,component,want,dig(val)))
                same+=equal;miss+=not equal;checked+=len(val);types[component]+=1
                seen[(layer,component,idx)]=want
                actual[(layer,component,i)]=want
                # Deliberately wrong, uniform-axis rule. Encoded use is restricted to comparison.
                n=r['n']//tp
                if n!=length:bad+=1;wrong_bytes+=length-n
    ans=dict(tag=name,tp=tp,ok=same,fail=miss,issues=fail[:20],n=types,bytes=checked,distinct=len(seen),wrong_count=bad,missing_bytes=wrong_bytes,pair_dup=sum(z==actual.get((l,c,i+1))for (l,c,i),z in actual.items()if c in 'kv'and i%2==0))
    out.write_text(json.dumps(ans,indent=1));print(name,tp,same,miss,bad,wrong_bytes)
    assert len(seen)==len(set(seen.values()))
    assert not miss and same==16*3*tp
if __name__=='__main__':
    for name in sys.argv[1:]:verify(name)
