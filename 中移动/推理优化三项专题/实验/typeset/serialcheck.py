"""Check every paired answer from the independent replay, in original question order."""
from loadtest import *
orderids=['forward1','forward2','single','reverse','forward3']
orderlabels=['首批','次批','单发','倒序','末批']
serialtags=['seq6orig','seq6lean']
def loadseq(t):
    label=serialtags.index(t)
    config=confu(t)
    assert config['cards']==list(range(4,10)) and config['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert ('moepipe.Lean'in config['cmd'])==bool(label)
    expected=fields(series235(views235[label][0])[16][0]['rows'],'q')
    q=rows(t,'order235')
    assert len(q)==20 and len(set(fields(q,'salt')))==20
    assert fields(q,'mode')==orderids[:2]+['single']*16+orderids[-2:]
    collection={}
    for k,v in enumerate(q):
        cur=v['mode'];u=v['rows']
        assert v['idx']==k and v['b']==len(u)==v['delta']['request_success_total']
        assert v['s']==7808 and v['n']==384 and v['delta'].get('prefix_cache_hits_total',0)==0
        a=[k-2] if cur=='single' else list(range(16))[::(-1 if cur=='reverse' else 1)]
        assert fields(u,'index')==a
        for x in u:
            assert x['q']==expected[x['index']] and x['s']==7808 and len(x['ids'])==x['n']==384
            assert x['a']==hashlib.sha256(json.dumps(x['ids'],separators=(',',':')).encode()).hexdigest()
            assert sum(y[0]for y in x['t'])==384 and x['ttft']==x['t'][0][1]
            collection.setdefault(cur,[]).append(x)
    for z in collection.values():
        z.sort(key=lambda x:x['index'])
        assert fields(z,'q')==expected and len(set(expected))==16
    return [collection[c]for c in orderids]
def prefixsize(a,b):
    assert a['q']==b['q']
    return next((i for i,(m,n)in enumerate(zip(a['ids'],b['ids'],strict=True)) if m!=n),384)
def combos235():
    a,b=[loadseq(t)for t in serialtags]
    assert fields(rows(serialtags[0],'order235'),'salt')==fields(rows(serialtags[1],'order235'),'salt')
    tests=[]
    for (t,name),u in zip(views235,(a,b)):
        for ix in [1,3,4,2]:
            tests.append((name,'首批与'+orderlabels[ix],u[0],u[ix]))
    for l,r in enumerate(orderlabels):
        tests.append(('两种装载',r+'对照',a[l],b[l]))
    return tests
def serial235(d):
    tests=combos235()
    matrix=[]
    for name,what,x,y in tests:
        sizes=list(map(prefixsize,x,y))
        summary=[name,what,*[sum(v>=n for v in sizes)for n in (1,32,128,384)],fmt(med(sizes),1)]
        print('comparison',summary,sizes)
        if what!='首批与单发':matrix.append(summary)
    for name in serialtags:
        seq=rows(name,'order235')
        print('sequence',name,runner(name)['size'],[(k,fmt(sumf(v,'sec')),int(delta(v,'num_preemptions_total')))for k,v in group(seq,lambda x:x['mode']).items()])
    src='seq6orig seq6lean · order235.jsonl · src/order235.py · env/repeat235.sh'
    d.add('serial235','同一批长输入在两次运行中从开头连续一致的回答数',
          '14 16 9 10 10 10 13','装载方式|提交次序|首个|前 32|前 128|全部|连续中位数',
          matrix,src)
