"""Pre-commit both arms of the all eligible Impress holdout."""
from pathlib import Path
import json,hashlib,random
dest=Path('raw/desktop')
uids=[x['id']for x in json.loads((dest/'transfer.json').read_text())['cases']]
assert len(uids)==len(set(uids))==35
random.Random(92936).shuffle(uids)
for name,reverse in [('transferA',0),('transferB',1)]:
    design=[]
    for j,u in enumerate(uids):
        pair=[[name+'_ref',u,27512,1,1440,True,'reference'],[name+'_opt',u,27512,6,960,True,'grammar']]
        design.extend(pair[::-1]if (j+reverse)%2 else pair)
    for path in [Path('app')/(name+'.json'),dest/(name+'.json')]:
        txt=json.dumps(design,indent=1)
        if path.exists():assert path.read_text()==txt
        else:path.write_text(txt);path.chmod(0o644)
    print(name,hashlib.sha256(txt.encode()).hexdigest())
