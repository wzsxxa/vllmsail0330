"""Schedule equally budgeted paired tests of the guarded route across applications.
The control, planner and joint arms use the same commands, scoring and budgets.
"""
from pathlib import Path
import hashlib,json,random,itertools
root=Path('raw/desktop')
uid=[x['id']for v in ('selection','transfer')for x in json.loads((root/(v+'.json')).read_text())['cases']]
assert len(set(uid))==len(uid)==91
rng=random.Random(4619);rng.shuffle(uid)
arms=[('raw',1,1440,'reference'),('ui',6,960,'grammar'),('joint',6,960,'grammar')]
perms=list(itertools.permutations(arms));rng.shuffle(perms)
for i,tag in enumerate(('flexA','flexB')):
    seq=[]
    for j in range(len(uid))[::1-2*i]:
        for k,n,s,m in perms[j%6][::1-2*i]:
            seq.append([tag+'_'+k,uid[j],37401+2*i+int(k=='joint'),n,s,True,m])
    txt=json.dumps(seq,indent=1)
    for p in (root,Path('app')):
        target=p/(tag+'.json')
        if target.exists():assert target.read_text()==txt
        else:target.write_text(txt)
        target.chmod(0o644)
    print(tag,hashlib.sha256(txt.encode()).hexdigest())
