"""All single-file in-place Writer, Calc, Impress tasks. Crossover across devices at a fixed total 12 actions and 384 output token limit per call."""
from pathlib import Path
import itertools,random,json,hashlib
raw=Path('raw/desktop')
uid=[x['id']for v in ['selection','transfer']for x in json.loads((raw/(v+'.json')).read_text())['cases']]
assert len(set(uid))==len(uid)==91
rng=random.Random(270409);rng.shuffle(uid)
options=[['raw',1,1440,'reference'],['ui',6,960,'grammar'],['joint',6,960,'grammar']]
perms=list(itertools.permutations(options));rng.shuffle(perms)
orders={u:perms[j%6]for j,u in enumerate(uid)}
for i,name in enumerate(['crossA','crossB']):
    group=[]
    for u in uid[::1-2*i]:
        for k,c,w,f in orders[u][::1-2*i]:
            port=(37202+2*i if k=='joint'else 37201+2*i)
            group.append([name+'_'+k,u,port,c,w,True,f])
    text=json.dumps(group,indent=1)
    for source in [raw,Path('app')]:
        p=source/(name+'.json')
        if p.exists():assert p.read_text()==text
        else:p.write_text(text);p.chmod(0o644)
    print(name,hashlib.sha256(text.encode()).hexdigest())
