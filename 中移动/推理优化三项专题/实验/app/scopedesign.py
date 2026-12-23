"""Same tasks and budgets as the preceding three-arm experiment. Add the conservative rule with the same optimized inference service."""
from pathlib import Path
import hashlib,json,random,itertools
root=Path('raw/desktop')
ids=[u['id']for name in ('selection','transfer')for u in json.loads((root/(name+'.json')).read_text())['cases']]
assert len(set(ids))==91
rng=random.Random(23659);rng.shuffle(ids)
arms=[('raw',1,1440,'reference'),('ui',6,960,'grammar'),('limit',6,960,'grammar'),('joint',6,960,'grammar')]
perms=list(itertools.permutations(arms));rng.shuffle(perms)
for i,tag in enumerate(('scopeA','scopeB')):
    plan=[]
    for j in range(len(ids))[::1-2*i]:
        for mode,k,size,alg in perms[j%len(perms)][::1-2*i]:
            plan.append([tag+'_'+mode,ids[j],37501+2*i+int(mode in ('joint','limit')),k,size,True,alg])
    assert len(plan)==364
    text=json.dumps(plan,indent=1)
    for folder in (root,Path('app')):
        fp=folder/(tag+'.json')
        if fp.exists():assert fp.read_text()==text
        else:fp.write_text(text)
        fp.chmod(0o644)
    print(tag,hashlib.sha256(text.encode()).hexdigest())
