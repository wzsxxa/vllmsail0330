"""Re-count the two paired desktop series with and without the client's automatic final save."""
from crossmodel import *
rules=['文件通过','任务通过','主动保存']
def score3(x):
    f=int(x['file_score'])
    assert x['score']==(0 if x['status']=='unsupported'else f)
    if x['status']=='saved':
        last=x['steps'][-1]['ops'][-1]
        assert last['tool']=='save' and not last['err']
    return f,int(x['score']),int(f and x['status']=='saved')
def author_groups():
    for model,family in [('主模型','scope'),('较小模型','check')]:
        g=flat([getpairs(family+c,'_raw','_joint')for c in 'AB'])
        assert len(g)==182
        yield model,g
def zoomtest():
    data=jo(RAW/'desktop/zoom_check.json')
    assert len(data)==8 and len(set(fields(data,'id')))==1 and len(set(fields(data,'run')))==8
    for q in data:
        r,=[v for v in visits(q['run'])if v['id']==q['id']]
        assert all(q[k]==r[k]for k in ('id','receipt','status','score','file_score','inhash','outhash'))
        assert [(cmd,err) for cmd,num,err in q['actions']]==[(op['tool'],op['err'])for y in r['steps']for op in y['ops']]
        assert q['initial']==260 and q['file_score']==1 and q['final']<q['initial']
        assert q['final']==[n for cmd,n,e in q['actions']if cmd=='zoom' and not e][-1]
    return data
def rules20(d):
    zoomtest()
    tab=[]
    for label,g in author_groups():
        for rule,n in enumerate(rules):
            z=[tuple(dict(u,score=score3(u)[rule])for u in pair)for pair in g]
            tab.append([label,n,*partition(z)[1:4],*gaprow(z,3)[:3]])
    d.add('finish20','同一批文件采用三种交付判定时的通过次数和全程速度',
        '13 12 10 10 10 10 10 11','模型|判定|原通过|新通过|共同数|原全程|新全程|全程增幅',
        tab,'visits/scope{A,B}_{raw,joint} · check{A,B}_{raw,joint} · desktop/second_read.json · desktop/zoom_check.json · app/zoomcheck.py')
