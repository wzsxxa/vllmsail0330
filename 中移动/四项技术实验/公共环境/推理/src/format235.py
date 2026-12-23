"""Pair identical meter questions on one PP6 service; the grammar encodes only field widths and count."""
import json,re,sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from meter235 import request,invoke,kinds
import measure as m
FORMAT=r'[0-9]{4}:[0-9]{6}(\n[0-9]{4}:[0-9]{6}){31}'
@contextmanager
def formatting(enabled):
    original=m.post
    def submit(url,d=None,stream=False):
        assert url=='/v1/completions'and 'structured_outputs'not in d
        return original(url,dict(d,structured_outputs={'regex':FORMAT}),stream)
    if enabled:m.post=submit
    try:yield
    finally:m.post=original

def run(tag):
    m.boot(tag)
    assert m.meta['cards']==list(range(4,10)) and m.meta['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert 'moepipe.Lean'in m.meta['cmd']
    materials={(i,mode):request(i,mode)for i in range(16)for mode in kinds}
    for k in kinds:
        assert m.chatid(materials[0,k][1])==materials[0,k][0]
    # A held-out warm-up prompt has no ledger keys from this test. Its output is never scored.
    warm=m.prom(('format-sanity',0),2048)
    m.req(warm,64,cache_salt=m.sha(('warm-meter',0)))
    with formatting(True):
        record=invoke((16,'warm',(warm,'',[],[])),m.sha(('warm-meter',1)),m.now())
    assert re.fullmatch(FORMAT,record['answer']),repr(record['answer'][:45])
    print('format-warm',record['n'],len(record['answer'].splitlines()),flush=True)
    with (m.dest/'format.jsonl').open('x',buffering=1)as f,ThreadPoolExecutor(16)as pool:
        for batch in range(6):
            phase=min(batch,5-batch);rep=batch//3
            case=[(i,kinds[(i+phase)%3])for i in range(16)]
            if rep:case.reverse()
            prepared=[(i,mode,materials[i,mode])for i,mode in case]
            for turn in range(2):
                flag=bool((batch+turn)%2)
                salt=m.sha(('reading-format',batch,turn))
                before=m.stats()
                with formatting(flag):
                    start=m.now()
                    rows=list(pool.map(lambda work:invoke(work,salt,start),prepared))
                    sec=m.now()-start
                diff=m.diff(before)
                assert diff['request_success_total']==16 and diff.get('prefix_cache_hits_total',0)==0
                v=dict(batch=batch,rep=rep,turn=turn,flag=flag,pattern=FORMAT if flag else None,salt=salt,sec=sec,delta=diff,rows=rows)
                print(json.dumps(v,separators=(',',':')),file=f)
                print(tag,batch,turn,flag,round(sec,3),diff.get('num_preemptions_total'),sum(q['n']for q in rows),
                      [sum(q['counts'][k]for q in rows)for k in ('exact','ordered','restored_hits')],flush=True)
if __name__=='__main__':run(sys.argv[1])
