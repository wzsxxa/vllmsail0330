"""Counterbalance all four agent conditions. Seed and manifest fixed before the first timed run."""
from pathlib import Path
import json,random,hashlib,sys
root=Path('raw/desktop')
ids=[r['id']for r in json.loads((root/'selection.json').read_text())['cases']]
assert len(set(ids))==56
rng=random.Random(81220)
rng.shuffle(ids)
allorders=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
conds=[('full1',1,1440),('small1',1,960),('full6',6,1440),('small6',6,960)]
for rnd in range(2):
    rows=[]
    for i,uid in enumerate(ids):
        order=allorders[i%4]
        for j in (order if rnd==0 else order[::-1]):
            tag,cap,width=conds[j]
            rows.append(['world'+str(rnd)+'_'+tag,uid,27512,cap,width,True])
    p=Path('app')/('plan'+str(rnd)+'.json')
    data=json.dumps(rows,indent=1)
    if p.exists():assert p.read_text()==data
    else:p.write_text(data)
    p.chmod(0o644)
    print(rnd,len(rows),hashlib.sha256(p.read_bytes()).hexdigest(),rows[0])
    (root/p.name).write_text(data)
