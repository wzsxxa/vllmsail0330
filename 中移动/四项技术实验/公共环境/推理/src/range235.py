"""Separate six-stage service. Cross two field types on 16 existing and 16 previously unseen synthetic sheets.
The value constraint states a business rule shared by every source row. No key or lookup result is in the grammar.
"""
import sys,json,random,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import meter235 as task
import measure as m
import format235 as arm
BASE=arm.FORMAT
NONZERO=r'[0-9]{4}:[1-9][0-9]{5}(\n[0-9]{4}:[1-9][0-9]{5}){31}'
OLD=task.records

def fresh(i):
    assert 0<=i<16
    rnd=random.Random(960235+i)
    start=rnd.randrange(1000,9453)
    numbers=rnd.sample(range(100000,1000000),416)
    lines=[(start+j,rnd.choice('东南西北'),v)for j,v in enumerate(numbers)]
    seq=list(range(24*i+5,24*i+37))
    spaced=[j*13+rnd.randrange(13)for j in range(32)]
    user=spaced.copy();rnd.shuffle(user)
    assert user!=spaced
    return lines,[seq,spaced,user]

def inputs(make):
    # Materialize all prompts on the main thread before any client connections are open.
    task.records=make
    try:
        return {(i,k):task.request(i,k)for i in range(16)for k in task.kinds}
    finally:
        task.records=OLD

def run(tag):
    m.boot(tag)
    assert m.meta['cards']==list(range(4,10)) and m.meta['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert 'moepipe.Lean' in m.meta['cmd']
    books=[inputs(f)for f in (OLD,fresh)]
    assert len({m.sha(ids) for d in books for ids,_,_,_ in d.values()})==96
    for name in task.kinds:
        for book in books:
            assert m.chatid(book[0,name][1])==book[0,name][0]
    basis=[]
    for n in range(16):
        vals,targets=fresh(n)
        basis.append(dict(readings=vals,targets=dict(zip(task.kinds,targets,strict=True))))
    with (m.dest/'newcards.json').open('x')as f:
        json.dump(basis,f,separators=(',',':'),ensure_ascii=False)
        f.write('\n')
    m.req(m.prom(('range-warm',0),2048),64,cache_salt=m.sha(('range-warm',0)))
    for index,pattern in enumerate([BASE,NONZERO],1):
        arm.FORMAT=pattern
        prompt=m.prom(('range-warm',index),2048)
        with arm.formatting(True):
            result=task.invoke((16,'warm',(prompt,'',[],[])),m.sha(('range-warm',index)),m.now())
        assert re.fullmatch(pattern,result['answer'])
        print('ready',index,result['n'],flush=True)
    with (m.dest/'range.jsonl').open('x',buffering=1)as f,ThreadPoolExecutor(16)as pool:
        for batch in range(6):
            phase=batch%3
            sample=batch//3
            jobs=[(i,task.kinds[(i+phase)%3])for i in range(16)]
            items=[(i,k,books[sample][i,k])for i,k in jobs]
            for turn in (0,1):
                constrained=bool((batch+turn)%2)
                arm.FORMAT=NONZERO if constrained else BASE
                salt=m.sha(('range-reading',batch,turn))
                before=m.stats()
                with arm.formatting(True):
                    begin=m.now()
                    data=list(pool.map(lambda work:task.invoke(work,salt,begin),items))
                    sec=m.now()-begin
                delta=m.diff(before)
                assert delta['request_success_total']==16 and delta.get('prefix_cache_hits_total',0)==0
                output=dict(batch=batch,sample=sample,turn=turn,constrained=constrained,pattern=arm.FORMAT,
                            salt=salt,sec=sec,delta=delta,rows=data)
                print(json.dumps(output,separators=(',',':')),file=f)
                print(tag,batch,turn,constrained,round(sec,3),sum(x['n']for x in data),
                      [sum(x['counts'][k]for x in data)for k in ('ordered','order_hits','id_hits')],flush=True)
    arm.FORMAT=BASE
if __name__=='__main__':run(sys.argv[1])
