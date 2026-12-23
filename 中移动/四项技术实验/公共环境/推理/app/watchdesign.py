"""Post hoc validation of target-aware tool feedback and checks on the same complete file set."""
from pathlib import Path
import hashlib,json,random,itertools
root=Path('raw/desktop')
uid=[x['id']for x in json.loads((root/'selection.json').read_text())['cases']]
assert len(set(uid))==len(uid)==56
rng=random.Random(28913);rng.shuffle(uid)
perms=list(itertools.permutations(('plain','scoped','check')));rng.shuffle(perms)
for i,tag in enumerate(('watchA','watchB')):
    seq=[]
    for j in range(len(uid))[::1-2*i]:
        for k in perms[j%6][::1-2*i]:
            seq.append([tag+'_'+k,uid[j],37312,6,960,True,'grammar'])
    txt=json.dumps(seq,indent=1)
    for p in (root,Path('app')):
        target=p/(tag+'.json')
        if target.exists():assert target.read_text()==txt
        else:target.write_text(txt)
        target.chmod(0o644)
    print(tag,hashlib.sha256(txt.encode()).hexdigest())
