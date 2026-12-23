"""Client interruptions: verify the complete restarts, not imputed batches."""
from paired13 import *
def root():
    for k in ('中断现场','interrupted'):
        p=ROOT/k
        if (p/'ms8kc_clientTERM').is_dir():return p
def audit():
    base=root()
    if not base:return []
    data=[]
    for t in ['ms22a','ms22b','ms8kc']:
        folder=base/(t+'_clientTERM')
        event=j(folder/'exit_record.json')
        assert event['server']==t and event['abandoned'] and event['client_status']==143
        old=j(folder/'runner.json')
        new=j(D/t/'runner.json')
        assert old['ts']<new['ts'] and 'rc'not in old and 'rc'in new
        assert all(old[k]==new[k]for k in ['cmd','tag','checkpoint','cards','env'])
        def past(s):return list(map(json.loads,(folder/(s+'.jsonl')).read_bytes().splitlines()))
        if t=='ms22a':
            assert len(past('new22_affinity'))==14 and len(read('routes','new22_affinity'))==24
            assert [len(past('new22_'+k))for k in ['fail','mixed','skew']]==[6,18,18]
        for group,n in ([('grid',78)] if t=='ms22a'else [('check',72),('rolling',11)]if t=='ms8kc'else []):
            first=past(group);repeat=read(t,group)
            assert len(first)==n and len(repeat)==(12 if group=='rolling'else n)
            assert max(x['ts']+x['sec']for x in first)<new['ts']
            for x,y in zip(first,repeat[:n],strict=True):
                assert (x['rep'],x['tokens'])==(y['rep'],y['tokens'])and digest(x['rows'])==digest(y['rows'])
                assert [(q['s'],q['n'])for q in x['rows']]==[(q['s'],q['n'])for q in y['rows']]
            if group=='rolling':continue
            def trial(rows):
                timed=[q for q in rows if q['rep']>=0]
                return dict(n=len(timed),tokens=sum(z['tokens']for z in timed),elapsed=sum(z['sec']for z in timed))
            a,b=trial(first),trial(repeat)
            assert a['tokens']==b['tokens'] and a['n']==b['n']
            data.append(dict(tag=t,group=group,n=a['n'],tokens=a['tokens'],first=a['elapsed'],complete=b['elapsed'],relative=a['elapsed']/b['elapsed']-1))
    for t,groups in [('ms22a',[('grid',78)]),('ms22b',[]),('ms8c',[('check',47)])]:
        folder=base/(t+'_accountStop')
        event=j(folder/'exit_record.json')
        assert event['server']==t and event['abandoned'] and event['client_status']is None
        old=j(folder/'runner.json');new=j(D/t/'runner.json')
        assert old['ts']<new['ts'] and 'rc'not in old and new['rc']==0
        assert all(old[k]==new[k]for k in ['cmd','tag','checkpoint','cards','env'])
        for group,n in groups:
            oldrows=list(map(json.loads,(folder/(group+'.jsonl')).read_bytes().splitlines()))
            final=read(t,group)
            assert len(oldrows)==n and len(final)==(78 if group=='grid'else 72)
            assert max(x['ts']+x['sec']for x in oldrows)<new['ts']
            for x,y in zip(oldrows,final[:n],strict=True):
                assert (x['rep'],x['tokens'])==(y['rep'],y['tokens'])and digest(x['rows'])==digest(y['rows'])
                assert [(q['s'],q['n'])for q in x['rows']]==[(q['s'],q['n'])for q in y['rows']]
            data.append(dict(tag=t,group=group,records=n,excluded=True,partial=n<len(final)))
        if t=='ms22a':
            assert len((folder/'new22_affinity.jsonl').read_bytes().splitlines())==7
    return data
if __name__=='__main__':print(audit())
