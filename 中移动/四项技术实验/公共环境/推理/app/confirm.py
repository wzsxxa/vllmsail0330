"""Three prospective paired trials using the same 56 tasks and one fixed operating point."""
from pathlib import Path
import random,json,hashlib
def launch(name,seed,flip=False,port=27512):
    root=Path('raw/desktop')
    ids=[z['id']for z in json.loads((root/'selection.json').read_text())['cases']]
    assert len(ids)==len(set(ids))==56
    random.Random(seed).shuffle(ids)
    arms=[['ref','reference',1,1440],['opt','grammar',6,960]]
    data=[]
    for j,uid in enumerate(ids):
        for suffix,mode,n,pixels in (arms if (j%2==0)^flip else arms[::-1]):
            data.append([name+'_'+suffix,uid,port,n,pixels,True,mode])
    text=json.dumps(data,indent=1)
    for path in [Path('app')/f'{name}.json',root/f'{name}.json']:
        if path.is_file():assert path.read_text()==text
        else:path.write_text(text)
        path.chmod(0o644)
    print(name,hashlib.sha256(text.encode()).hexdigest())
if __name__=='__main__':
    launch('proofA',1631)
    launch('proofB',1631,True)
    launch('proofC',4109)
    launch('proofM',1631,False,27612)
    launch('proofN',1631,True,27612)
