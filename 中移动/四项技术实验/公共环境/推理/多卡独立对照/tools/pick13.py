"""Select a single communication algorithm and one contiguous range before HTTP testing."""
from paired13 import *
def proposal(n,output=True):
    candidates=[]
    for path,tag in [('direct','out'),('staged','stage')]:
        a=micro(tag+str(n))
        limit=0;wins=[];base=[];alt=[]
        for size in [1,2,4,8,12,16,24,32]:
            if a[size]['direct']>.95*a[size]['base']:break
            if not all(a[size]['error']==0 for size in a):break
            base.append(a[size]['base']);alt.append(a[size]['direct'])
            wins.append(a[size]['base']-a[size]['direct'])
            limit=size
        candidates.append(dict(algorithm=path,rows=limit,score=sum(wins),before=base,after=alt))
        if output:
            print(path,limit,round(sum(wins),2))
            print([(r,round(z['base'],2),round(z['direct'],2))for r,z in a.items() if r<=64])
    choice=max(candidates,key=lambda q:q['score'])
    return dict(world=n,candidates=candidates,**choice)
if __name__=='__main__':
    z=proposal(int(sys.argv[1]));print('chosen',z['algorithm'],z['rows'])
    if '--write'in sys.argv: (D/('choice'+sys.argv[1]+'.json')).write_text(json.dumps(z,indent=1)+'\n')
