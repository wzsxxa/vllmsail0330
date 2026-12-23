from pathlib import Path
import hashlib,json,random
path=Path('raw/desktop')
uids=[x['id']for x in json.loads((path/'selection.json').read_text())['cases']]
assert len(uids)==56
names=[('ref',1,960,'reference'),('one',1,960,'grammar'),('six',6,960,'grammar'),('big',6,1440,'grammar'),('free',6,960,'grammar')]
seq=[]
rng=random.Random(28384);rng.shuffle(uids)
for i,uid in enumerate(uids):
    for j in rng.sample(range(len(names)),len(names)):
        s,b,w,p=names[j];seq.append(['equal_'+s,uid,27512,b,w,True,p])
for file in [Path('app/equal.json'),path/'equal.json']:
    text=json.dumps(seq,indent=1)
    if file.exists():assert file.read_text()==text
    else:file.write_text(text);file.chmod(0o644)
print(hashlib.sha256(text.encode()).hexdigest())
