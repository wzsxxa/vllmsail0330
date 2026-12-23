"""Score independent numeric readings at 7808 tokens. Align outputs by sheet, target list, pass."""
from serialcheck import *
recordtags=['meter6orig','meter6lean']
marknames={'adjacent':'连续','spaced':'分散顺序','shuffled':'分散乱序'}
def amounts(v):
    pairs=[list(map(int,w))for w in re.findall(r'(?<!\d)(\d{4})\s*[:：]\s*(\d{6})(?!\d)',v['answer'])]
    assert pairs==v['counts']['items']
    bykey=group(pairs,lambda x:x[0])
    reference=v['gold']
    assert len(reference)==32
    result=[]
    for j,g in enumerate(reference):
        point=pairs[j] if j<len(pairs)else [None,None]
        found=bykey.get(g[0],[])
        result.append([j+1,v['positions'][j]+1,*g,*point,int(point[0]==g[0]),int(point==g),
                     len(found),found[0][1]if len(found)==1 else None,int(found==[g])])
    return result
def check_row(v,card):
    perm=card['targets'][v['kind']]
    assert perm==v['positions'] and len(set(perm))==len(perm)==32
    assert [[card['readings'][j][k]for k in (0,2)]for j in perm]==v['gold']
    assert v['s']==7808 and 1<=len(v['ids'])==v['n']==sum(e[0]for e in v['events'])<=384
    assert v['a']==hashlib.sha256(json.dumps(v['ids'],separators=(',',':')).encode()).hexdigest()
    assert v['finish'] in ('stop','length')
    check=v['counts']
    keys=amounts(v)
    h,j,k=[sum(a[ix]for a in keys)for ix in [6,7,10]]
    assert (h,j,k)==tuple(check[q]for q in ['id_hits','order_hits','restored_hits'])
    assert check['ordered']==int(j==32 and len(check['items'])==32)
    assert check['reorder']==int(k==32 and len(check['items'])==32)
    literal='\n'.join(f'{x}:{y}'for x,y in v['gold'])
    assert check['exact']==int(v['answer'].strip()==literal)
def positionruns(t):
    model=confu(t)
    assert model['cards']==list(range(4,10))and model['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert ('moepipe.Lean'in model['cmd'])==bool(recordtags.index(t))
    basis=jo(RAW/'inventory'/'readingcards.json')
    assert len(basis)==16
    for q in basis:
        assert len(q['readings'])==416==len({r[0]for r in q['readings']})==len({r[2]for r in q['readings']})
        assert sorted(q['targets']['shuffled'])==q['targets']['spaced'] and q['targets']['shuffled']!=q['targets']['spaced']
        assert [a//13 for a in q['targets']['spaced']]==list(range(32))
    units=rows(t,'meter')
    assert len(units)==len(set(fields(units,'salt')))==6
    tasks={}
    for i,b in enumerate(units):
        assert b['batch']==i and b['rep']==i//3 and b['delta'].get('prefix_cache_hits_total',0)==0
        assert b['delta']['request_success_total']==len(b['rows'])==16
        assert fields(b['rows'],'sheet')==list(range(16))[::(1 if i<3 else -1)]
        for v in b['rows']:
            sheet=v['sheet'];kind=v['kind']
            key=(b['rep'],sheet,kind)
            assert key not in tasks and kind==list(marknames)[(sheet+min(i,5-i))%3]
            check_row(v,basis[sheet])
            if b['rep']:assert v['q']==tasks[0,sheet,kind]['q']
            tasks[key]=v
    assert len(tasks)==96 and len(set(fields(list(tasks.values()),'q')))==48
    return tasks
def reading_pairs():
    a,b=[positionruns(t)for t in recordtags]
    assert list(a)==list(b)
    assert fields(rows(recordtags[0],'meter'),'salt')==fields(rows(recordtags[1],'meter'),'salt')
    for k,v in a.items():assert all(v[c]==b[k][c]for c in ('text_sha','q','s','gold','positions'))
    return a,b
def key_summary(v):
    q=fields(v,'counts')
    return [sumf(v,'n'),*[sumf(q,f)for f in ('ordered','order_hits','restored_hits','reorder','exact','id_hits')]]
def score_meter(d):
    orig,lean=reading_pairs()
    tab=[]
    for t,z in zip(recordtags,[orig,lean]):
        print('readback',t,runner(t)['size'],'pre',fields([r['delta']for r in rows(t,'meter')],'num_preemptions_total'))
        for kind,txt in marknames.items():
            g=[r for k,r in z.items()if k[-1]==kind]
            print('stats',t,kind,key_summary(g),collections.Counter(v['finish']for v in g),collections.Counter(v['n']for v in g).most_common(3))
            print('variability',sum(z[0,i,kind]['a']==z[1,i,kind]['a']for i in range(16)))
    for k,name in marknames.items():
        ids=[q for q in orig if q[-1]==k]
        assert len(ids)==32
        u,v=[key_summary([arm[t]for t in ids])for arm in (orig,lean)]
        equal=sum(orig[q]['ids']==lean[q]['ids']for q in ids)
        lost=sum(orig[q]['counts']['ordered']>lean[q]['counts']['ordered']for q in ids)
        got=sum(orig[q]['counts']['ordered']<lean[q]['counts']['ordered']for q in ids)
        print('paired',k,equal,lost,got)
        tab.append([name,u[1],v[1],u[2],v[2],u[3],v[3],equal])
    d.add('meter235','相同长输入下完整答对的次数、逐行正确数和按单号核对的正确数',
          '14 9 9 10 10 10 10 11','摘录顺序|原全对|新全对|原逐行|新逐行|原按号|新按号|输出相同',tab,
          'meter6orig meter6lean · meter.jsonl · inventory/readingcards.json · src/meter235.py · env/meter235.sh')
