"""Freeze a transfer test. Keep the desktop programs byte-for-byte identical. Change only the checkpoint and the randomized trial schedule."""
from pathlib import Path
import json,hashlib,random
base=Path('raw/desktop')
ids=[r['id']for name in ('selection','transfer')for r in json.loads((base/(name+'.json')).read_bytes())['cases']]
assert len(set(ids))==len(ids)==91
random.Random(910285).shuffle(ids)
pairs=[]
for index,uid in enumerate(ids):
    actions=[('raw',1,1440,'reference'),('joint',6,960,'grammar')]
    for mode,cap,width,rule in actions[::1-2*(index%2)]:
        pairs.append([mode,uid,cap,width,rule])
for i,tag in enumerate(('checkA','checkB')):
    tasks=[[tag+'_'+m,uid,37601+2*i+int(m=='joint'),k,w,True,r] for m,uid,k,w,r in pairs[::1-2*i]]
    assert len(tasks)==182
    content=json.dumps(tasks,indent=1)
    for p in [base,Path('app')]:
        f=p/(tag+'.json')
        if f.exists():assert f.read_text()==content
        else:f.write_text(content)
        f.chmod(0o644)
    print(tag,hashlib.sha256(content.encode()).hexdigest())
