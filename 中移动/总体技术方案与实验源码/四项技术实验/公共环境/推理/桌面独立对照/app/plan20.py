"""Build a shuffled panel, then reverse both the task order and arm order on the next desktop."""
from pathlib import Path
import hashlib,itertools,json,random,time,sys
CASES=('selection','transfer')
ARMS=(('raw',1,1440,'reference'),('ui',6,960,'grammar'),('joint',6,640,'grammar'))
SEED=89767
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plan(root,tag,port,arms=ARMS,seed=SEED):
    names=[v['id']for f in CASES for v in json.loads((root/(f+'.json')).read_bytes())['cases']]
    assert len(names)==len(set(names))==91
    r=random.Random(seed);r.shuffle(names)
    orders=list(itertools.permutations(arms))
    r.shuffle(orders)
    tasks=[[tag+'_'+name,uid,port,n,width,True,rule] for j,uid in enumerate(names)for name,n,width,rule in orders[j%len(orders)]]
    assert tag[-1]in 'AB'
    return tasks if tag[-1]=='A'else tasks[::-1]
def register(tag,port,arms=ARMS,seed=SEED,entry='field20.py'):
    folder=Path('raw/desktop')
    table=plan(folder,tag,port,arms,seed)
    assert not any((Path('app/desk/out')/r[0]).exists()for r in table)
    cfg=folder/(tag+'.json')
    with cfg.open('x')as f:json.dump(table,f,indent=1)
    other=Path('app')/cfg.name
    with other.open('xb')as f:f.write(cfg.read_bytes())
    other.chmod(0o644)
    sources=['actions.py','agent.py','bridge.py','slides_agent.py','fast.py','visual.py','equal.py','both_apps.py','assurance.py',
             'flexible.py','scopeedit.py','plan20.py','fullscore.py','judge.py','audit.py',entry]
    with (folder/(tag+'.plan.json')).open('x')as f:
        json.dump(dict(tag=tag,seed=seed,created=time.time(),arms=arms,port=port,file=digest(cfg),
          code={p:digest(Path('app')/p)for p in sources},panels={name:digest(folder/(name+'.json'))for name in CASES}),f,indent=1)
if __name__=='__main__':register(sys.argv[1],int(sys.argv[2]))
