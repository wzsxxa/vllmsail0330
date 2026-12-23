"""Prospective paired runs. No task metadata used except the frozen case order and IDs."""
from pathlib import Path
import json,hashlib,random,sys
def plan(name,port,pairs,flip=False):
    path=Path('raw/desktop')
    ids=[r['id']for r in json.loads((path/'selection.json').read_text())['cases']]
    assert len(ids)==len(set(ids))==56
    rng=random.Random(971);rng.shuffle(ids)
    rows=[]
    for i,u in enumerate(ids):
        cols=pairs[::-1]if (i%2==0)^flip else pairs
        for label,profile,k,size in cols:rows.append([name+'_'+label,u,port,k,size,True,profile])
    data=json.dumps(rows,indent=1)
    file=Path('app')/f'{name}.json'
    for p in (file,path/file.name):
        if p.exists():assert p.read_text()==data
        else:p.write_text(data)
        p.chmod(0o644)
    print(name,len(rows),hashlib.sha256(data.encode()).hexdigest())
if __name__=='__main__':
    common=[('ref','reference',1,1440),('opt','grammar',6,768)]
    plan('pairA',27512,common)
    plan('pairB',27512,common,True)
    plan('pairM',27612,common)
    plan('pairN',27612,common,True)
