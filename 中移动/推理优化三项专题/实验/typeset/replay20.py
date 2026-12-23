"""Count reserve/evict records and compare the reconstructed desktop-independent GPU measurements."""
import re,hashlib,json,collections
from first20 import *
def alignp(old,new):
    orig,probe=[rows(t,'pool')for t in (old,new)]
    a,b=[tag(t)for t in (old,new)]
    assert a['checkpoint']==b['checkpoint']
    for t in (a,b):
        args=t['cmd']
        assert args[args.index('--kv-cache-memory-bytes')+1]=='2147483648'
        assert ('--kv-cache-dtype'in args)==(old=='poolk6')
    v=[]
    for u,z in zip(orig,probe,strict=True):
        assert all(u[k]==z[k]for k in ('rep','case','base','s','n','b','index','delta'))
        for x,y in zip(u['rows'],z['rows'],strict=True):
            assert all(x[k]==y[k]for k in ('s','n','req','tenant','q'))
            v.append(dict(index=z['index'],rep=z['rep'],b=z['b'],same=x['a']==y['a']))
    assert len(v)==63
    events=rows(new,'events')
    assert len(probe)==30 and events[-1]['free']==40
    assert sum(r['kind']=='preempt'for r in events)==delta(probe,'num_preemptions_total')
    assert sum(r.get('status')=='FINISHED_LENGTH_CAPPED'for r in events)==63
    print(old,new,a['cards'],b['cards'],sumf(v,'same'),len(events))
    return v,probe
def contest(t,ori):
    record=rows(t,'replay')
    ref=rows(ori,'pool')
    e=rows(t,'events')
    assert len(record)==24 and len(ref)==30 and e[-1]['free']==40
    assert tag(t)['cards']==tag(ori)['cards']and tag(t)['checkpoint']==tag(ori)['checkpoint']
    req={}
    for r in record:
        assert r['delta'].get('prefix_cache_hits_total',0)==0 and r['delta']['request_success_total']==r['b']
        orig=ref[r['rep']*10+r['index']]
        assert orig['b']==r['b']and orig['index']==r['index']and r['b'] in (5,6)
        for i,(u,v)in enumerate(zip(r['rows'],orig['rows'],strict=True)):
            assert u['q']==v['q']and u['n']==len(u['ids'])==v['n']and u['j']==i
            assert hashlib.sha256(json.dumps(u['ids'],separators=(',',':')).encode()).hexdigest()==u['a']
            k=r['rep'],r['index'],i
            req.setdefault(k,{})[r['shape']]=u
    assert len(req)==33 and sum(r.get('status')=='FINISHED_LENGTH_CAPPED'for r in e)==132
    assert sum(r['kind']=='preempt'for r in e)==delta(record,'num_preemptions_total')
    seen=set();order=collections.defaultdict(list)
    for c in e:
        if c['kind']=='extend'and c['rid']not in seen:
            seen.add(c['rid'])
            rep,index,key,j=re.search(r'rp(\d+)_(\d+)_(\w+)_(\d+)',c['rid']).groups()
            order[(int(rep),int(index),key)].append(int(j))
    assert len(order)==24
    fits=[]
    for r in record:
        norm=list(range(r['b']))
        fits.append(order[(r['rep'],r['index'],r['shape'])]==norm[::(-1 if r['shape'].endswith('R')else 1)])
    assert len(fits)==24 and all(fits)
    print(t,'order',sum(fits),'/',len(fits),'preempt',delta(record,'num_preemptions_total'))
    def compare(a,b):
        d=[next((i+1 for i,(x,y)in enumerate(zip(v[a]['ids'],v[b]['ids'],strict=True))if x!=y),0)for v in req.values()]
        pos=[n for n in d if n]
        print(a,b,len(d)-len(pos),min(pos,default=0),collections.Counter(pos).most_common(4))
        return len(d)-len(pos)
    return [compare('one','oneR'),compare('group','groupR'),compare('one','group'),compare('oneR','groupR'),int(delta(record,'num_preemptions_total'))]
def replay20(d,more=True):
    a1=[];a2=[]
    for title,old,new,other in [('未压缩','pool6','poolaudit_ref','seqbig'),('四位','poolk6','poolaudit_opt','seqcompact')]:
        z,b=alignp(old,new)
        def idem(x):return sumf([q for q in z if q['b']==x],'same')
        a1.append([title,int(delta(b,'prefix_cache_hits_total')),int(delta(b,'num_preemptions_total')),fmt(sumf(b,'sec')),*map(idem,(1,3,5,6))])
        if more:
            summary=contest(other,new)
            q=orderrecords(other)
            assert [sum(x[i]for x in q)for i in (4,5,6,7)]==summary[:4]
            a2.append([title,*summary])
    d.add('poolverify20','更换物理卡后按原顺序重做压力试验并核对输出摘要','12 12 10 12 10 10 10 10','方式|复用量|抢占|重测用时|单路|三路|五路|六路',a1,
          'pool6 poolk6 poolaudit_ref poolaudit_opt · pool · events · tools/paired.py')
    if more:d.add('play20','关闭跨批复用后相同输入在不同提交顺序下的输出一致数','11 13 13 13 13 10','方式|逐条正反|并发正反|正序对照|逆序对照|抢占',a2,'seqbig seqcompact · replay · events · src/replaypool.py · env/replaypool.sh')
def orderrecords(t):
    v=rows(t,'replay')
    e=rows(t,'events')
    hits=collections.Counter(re.search(r'rp\d+_\d+_\w+_\d+',r['rid'])[0]for r in e if r['kind']=='preempt')
    rows0=collections.defaultdict(dict)
    for x in v:
        for r in x['rows']:rows0[x['rep'],x['index'],r['j']][x['shape']]=r
    out=[]
    for (rnd,idx,j),cases in sorted(rows0.items()):
        a,b,c,d=[cases[k]for k in ('one','oneR','group','groupR')]
        assert a['q']==b['q']==c['q']==d['q']
        def gap(x,y):return next((n for n,(i,h)in enumerate(zip(x['ids'],y['ids'],strict=True),1)if i!=h),0)
        out.append([rnd+1,6 if idx==6 else 5,j+1,a['n'],int(a['a']==b['a']),int(c['a']==d['a']),int(a['a']==c['a']),int(b['a']==d['a']),
                     gap(c,d),hits[c['req']],hits[d['req']],a['q'][:16],*[x['a'][:14]for x in (a,b,c,d)]])
    changes=[r for r in out if not r[5]]
    print('first position',t,min(r[8]for r in changes),'changed after preemption',sum(bool(r[9]+r[10])for r in changes))
    assert all((r[5]==1)==(r[8]==0)for r in out)
    return out
def recovery_sheet(book):
    from sheets import txt
    results=[]
    for title,tagname in [('未压缩','seqbig'),('四位','seqcompact')]:
        for r in orderrecords(tagname):
            results.append([title,*r[:11],*map(txt,r[11:])])
    book.data('顺序复测','改变逐条和并发的次序后逐一核对生成序列',
       '逐条、并发两列在各自条件下比较正反两种次序。正序、逆序两列在相同次序下比较逐条与并发。1 表示相同。首差为并发正反首次变化的输出位置，从 1 起算，0 表示没有差异。显示摘要前缀，判定使用完整序列。',
       '方式|轮次|并发|请求序号|输出量|逐条|并发正反|正序|逆序|首差|正序抢占|逆序抢占|输入摘要|逐条正序|逐条逆序|并发正序|并发逆序',
       results,'12 9 9 12 10 9 12 8 8 9 12 12 22 20 20 20 20','seqbig、seqcompact · replay.jsonl、events.jsonl',None,2,'poolverify20 play20')
