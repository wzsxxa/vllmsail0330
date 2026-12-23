"""Frozen 4 by 3 request-length experiment, with common input documents."""
import json,random,hashlib
from pathlib import Path
SIZES=(256,384,512,768)
OUTPUTS=(64,128,256)
SHAPES=tuple((s,n) for s in SIZES for n in OUTPUTS)
SCHEDULE=(('ms8kc',),('ms8c',),('ms44c','ms44c_1'))
N=32
REPS=5
SEED=137
def phases():
    rows=[]
    for rep in range(-1,REPS):
        order=list(SHAPES)
        random.Random('fixed-sweep:%d:%d'%(SEED,rep)).shuffle(order)
        for s,n in order:rows.append([s,n,rep])
    return rows
def sha(v):return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
def salt(r,i,s,n):return sha(['interval',SEED,r,i,s,n])
def plan(t):
    rule=t/'raw/fixed_layout.json'
    cfg=json.loads(rule.read_bytes())
    limit=cfg['budget']*cfg['multiplier']
    return dict(rule=hashlib.sha256(rule.read_bytes()).hexdigest(),devices=cfg['cards'],seed=SEED,requests=N,
        selected=[[s,n,'two_tp4' if s*N>=limit else 'tp8']for s,n in SHAPES],
        order=phases(),schedule=[list(z) for z in SCHEDULE],
        sources={q:hashlib.sha256((t/q).read_bytes()).hexdigest()for q in ('src/sweepplan.py','src/boundary13.py','src/parallel13.py','src/measure.py')})
