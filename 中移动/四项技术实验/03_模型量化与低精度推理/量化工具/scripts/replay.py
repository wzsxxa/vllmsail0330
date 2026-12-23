"""Compare primary operator evidence against an independently rebuilt measurement."""
import argparse, hashlib, json, math, statistics as st, struct
from pathlib import Path
import evidence as ev
def cal_head(buf):
    offset=8+struct.unpack_from('<Q',buf)[0]
    return json.loads(buf[8:offset]),buf[offset:]
def calibration(a,b):
    original=(a/'calibration.safetensors').read_bytes()
    raw=cal_head(original)
    if (b/'calibration.safetensors').exists():
        other=(b/'calibration.safetensors').read_bytes()
    else:
        # In the distribution the repeated payload is shared with the primary file.
        other=(b/'calibration.prefix').read_bytes()+raw[1]
    for base,buf in [(a,original),(b,other)]:
        ev.ck(hashlib.sha256(buf).hexdigest()==(base/'calibration.sha256').read_text(encoding='utf-8').split()[0],'calibration payload')
    ev.ck(raw==cal_head(other)and len(raw[0])==769,'calibration tensor comparison')
def isolate(row):
    tm={};f={}
    for k,v in row.items():
        if k in ('samples','times')or k.endswith('_samples'):continue
        if (k=='us'and any(z in row for z in ('times','samples')))or k+'_samples'in row:
            if not v:ev.ck(row['m']==0,'unexpected missing timing')
            else:tm[k]=v
        else:f[k]=v
    return f,tm
def compare(other,strict=False):
    initial=ev.R
    try:
        ev.R=other
        sizes=ev.check_micro()
        ev.check_operators()
    finally:
        ev.R=initial
    calibration(initial,other)
    flags=[];timings=[]
    for f in ['capture/manifest.jsonl','cal/manifest.jsonl','codebook.json','kv_policy.json','value_edges.json','trace262.json']:
        if strict:ev.ck((initial/f).read_bytes()==(other/f).read_bytes(),f+' contents')
    def portable(p):
        data=json.loads((p/'reload.json').read_text(encoding='utf-8'))
        for item in data['records']:item.pop('sha256')
        return data
    if strict:ev.ck(portable(initial)==portable(other),'reloading')
    for stem,n in sorted(sizes.items()):
        f=stem+'.jsonl'
        a=ev.rows(f);b=list(map(json.loads,(other/f).read_text(encoding='utf-8').splitlines()))
        ev.ck(len(a)==len(b)==n,'row count '+f)
        mismatches=0;d=[]
        for i,(orig,repeat)in enumerate(zip(a,b),1):
            left,t=isolate(orig);right,u=isolate(repeat)
            if left!=right:mismatches+=1
            ev.ck(t.keys()==u.keys(),'timing columns')
            for key,x in t.items():
                err=u[key]/x-1;d.append(abs(err))
                timings.append(dict(test=stem,row=i,metric=key,original_us=x,replay_us=u[key],change=err,absolute=abs(err)))
        if strict:ev.ck(mismatches==0,'operator mismatch '+f)
        flags.append(dict(test=stem,N=n,changed=mismatches,timed=len(d),median=st.median(d) if d else None,p95=ev.pctile(d,.95)if d else None))
    return flags,timings
def stats(flags,timings):
    t=[x['absolute']for x in timings]
    return dict(files=len(flags),rows=sum(x['N']for x in flags),changed=sum(x['changed']for x in flags),
                timed=len(t),median=st.median(t),p95=ev.pctile(t,.95))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path,nargs='?',default=ev.ROOT/'replica')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    rows,timings=compare(a.results,a.results==ev.ROOT/'replica')
    if a.output:
        a.output.mkdir(parents=True,exist_ok=False)
        ev.write_csv(a.output,'operators',rows);ev.write_csv(a.output,'timings',timings)
    print(stats(rows,timings))
