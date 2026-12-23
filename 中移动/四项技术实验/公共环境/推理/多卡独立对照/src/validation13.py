"""Evaluate a frozen length-ratio rule at fixed concurrency on new prompts."""
import argparse,hashlib,json,sys,random
from pathlib import Path
SEED,REPS=211,5
RECOVERY=((256,64),(256,128),(384,64),(384,128))
UNSEEN=((192,160),(320,192),(448,256),(448,192),(576,320),(384,192),(640,160),(960,96))
LOADS=tuple((32,s,n)for s,n in RECOVERY+UNSEEN)
SCHEDULE=(('vx8',),('vx8k',),('vx44','vx44_1'))
SOURCES=('src/validation13.py','src/measure.py','src/parallel13.py','env/validate13.sh',
         'env/validate_group.sh','raw/sweep_plan.json','raw/final8.json',
         'raw/ms8kc/boundary.jsonl','raw/ms8c/boundary.jsonl','raw/ms44c/boundary.jsonl')
def select(b,s,n):
    assert b==32
    return 'two_tp4' if s>=2*n else 'tp8'
def plan(root):
    order=list(LOADS);random.Random(SEED*836).shuffle(order)
    return dict(seed=SEED,reps=REPS,schedule=list(map(list,SCHEDULE)),devices=list(range(4,12)),
        assignments=[[s,n,select(b,s,n),'recheck' if (s,n) in RECOVERY else 'new']for b,s,n in order],
        sources={k:hashlib.sha256((root/k).read_bytes()).hexdigest()for k in SOURCES})
if __name__=='__main__':
    import parallel13 as client
    assert tuple(sys.argv[1].split(','))in SCHEDULE
    assert json.loads(Path('raw/length_plan.json').read_bytes())['plan']==plan(Path('.'))
    client.CHECK=list(LOADS)
    client.run(argparse.Namespace(tags=sys.argv[1],name='validation',set='check',seed=SEED,
                                 reps=REPS,chunk=8192,kind='report',keep=False))
