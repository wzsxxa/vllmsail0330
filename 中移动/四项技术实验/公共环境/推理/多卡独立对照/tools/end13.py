"""Where does the batch time go? Each side follows its own last closed response."""
from paired13 import *
def end_of(r):
    q=max(r['rows'],key=lambda z:z['end'])
    # Split the very same end-to-end clock into three exact parts.
    a=q['first']
    b=q['last']-a
    c=r['sec']-q['last']
    assert a>0 and b>=0 and c>=0
    check_close(a+b+c,r['sec'])
    return dict(i=q['i'],head=a,output=b,last=c,all=r['sec'])
@lru_cache(None)
def phases(tag):
    p,q,k,loads,seed,reps=CASES[tag]
    assert tag in ['tuned8','repeat8','confirm8','direct8','opt4','repeat4','confirm4']
    pairs=paired(tag)[2]
    a,b=[run(m,'hold'if tag=='confirm4' and m==q else k,seed,reps,loads)[1]for m in [p,q]]
    groups={}
    for load in loads:
        rows=[]
        for x,y in zip(a[load],b[load],strict=True):
            assert digest(x['rows'])==digest(y['rows'])
            rows.append((end_of(x),end_of(y)))
        s=[{col:st.mean(x[t][col]for x in rows)for col in ('head','output','last','all')}for t in (0,1)]
        delta={k:s[0][k]-s[1][k]for k in s[0]}
        check_close(sum(delta[v]for v in ('head','output','last')),delta['all'])
        groups[load]=(s,delta,rows)
    return groups
if __name__=='__main__':
    for tag in sys.argv[1:]or['tuned8']:
        for k,(s,d,_) in phases(tag).items():
            print(k,' '.join('%.3f'%v for z in [*s,d]for v in z.values()))
