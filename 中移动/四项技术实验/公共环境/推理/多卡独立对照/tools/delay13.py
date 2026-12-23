"""Inspect first/last events in every 32-request batch for the two TP4 deployments."""
from paired13 import *
def audit():
    a,b,c=paired('same_layout')
    def events(tag):
        rows=[]
        for v in read(tag,'grid'):
            if v['b']!=32 or v['rep']<0:continue
            bunch=v['rows'];end=min(t['end']for t in bunch);late=[z['i']for z in bunch if z['first']>end]
            rows.append(dict(s=v['s'],n=v['n'],rep=v['rep'],q=digest(bunch),latest_start=max(t['begin']for t in bunch),
                first_close=end,last_first=max(t['first']for t in bunch),late=late,sec=v['sec']))
        assert len(rows)==25
        return rows
    x,y=map(events,('md8','ms44a'))
    paired_rows=[]
    for l,r in zip(x,y,strict=True):
        assert all(l[k]==r[k] for k in ('s','n','rep','q'))
        for z in (l,r):assert (z['last_first']>z['first_close'])==bool(z['late'])
        paired_rows.append(dict(x=l,y=r,saved=l['sec']-r['sec']))
    affected=[e for e in paired_rows if e['x']['late'] or e['y']['late']]
    overall=total(['same_layout'])
    return dict(pairs=paired_rows,delayed_pairs=len(affected),delayed=[sum(len(p[g]['late'])for p in paired_rows)for g in ('x','y')],
           saved_seconds=sum(z['saved']for z in affected),other_seconds=sum(z['saved']for z in paired_rows if z not in affected),
           overall_seconds=overall['ref']-overall['opt'])
if __name__=='__main__':
    v=audit();print({k:b for k,b in v.items()if k!='pairs'})
