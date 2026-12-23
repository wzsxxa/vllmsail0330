"""Compare the rejected startup with the limited capture. Do not pool any failed times."""
from paired13 import ROOT,D,j,server
from probe13 import verify
def startup():
    old=ROOT/'中断现场'/'ms8k_cap192'
    new=D/'ms8k'
    if not old.exists():return None
    x,y=(j(w/'runner.json')for w in (old,new))
    assert x['tag']==y['tag']=='ms8k' and x['rc']!=0 and 'ready'not in x and x['end_ts']<y['ts']
    assert y['rc']==0 and y['ready']>0
    for k in ('cards','cmd','checkpoint'):assert x[k]==y[k]
    assert {k:v for k,v in x['env'].items() if k!='MP13_ROWS'}=={k:v for k,v in y['env'].items() if k!='MP13_ROWS'}
    assert x['env']['MP13_ROWS']=='192' and y['env']['MP13_ROWS']=='32'
    text=(old/'service.log').read_text(errors='ignore')
    assert 'Exception trap:'in text and 'scatter_gather<8, 256>'in text
    assert 'Application startup complete' not in text and not (old/'grid.jsonl').exists()
    checked=verify('optimized8')
    groups=[]
    import ast
    for i in range(8):
        a,b=(j(w/f'peer_{i}.json')for w in (old,new))
        assert a['cut']==b['cut']==2 and a['sha256']==b['sha256']==checked['hash']
        assert a['secondary']==b['secondary'] and a['rank']==b['rank']==i
        assert a['observations']==[]
        used={ast.literal_eval(z['shape'])[0] for z in b['observations']if z['graph'] and z['direct']}
        other={ast.literal_eval(z['shape'])[0] for z in b['observations']if z['graph'] and not z['direct']}
        assert used=={1,2,4,8,16,24,32} and other=={40,48,56,64}
        groups.append(len(used))
    return dict(probe=checked['input_n'],old_s=x['end_ts']-x['ts'],new_s=y['ready'],ranks=len(groups),shapes=groups[0])
if __name__=='__main__':print(startup())
