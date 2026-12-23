"""Six-stage long-context correctness control, separate from the fixed-length timing runs.
Each sheet uses unique synthetic keys and readings. Consecutive, dispersed, and shuffled queries
are crossed with a second pass in reverse client order. Gold values never enter the selection list.
"""
import json,random,hashlib,re
from pathlib import Path
kinds=['adjacent','spaced','shuffled']
def records(i):
    assert 0<=i<16
    rng=random.Random(810235+i)
    first=rng.randrange(1000,9453)
    values=rng.sample(range(100000,1000000),416)
    sheet=[(first+p,rng.choice('东南西北'),v)for p,v in enumerate(values)]
    adjacent=list(range(24*i+5,24*i+5+32))
    scattered=[13*j+rng.randrange(13)for j in range(32)]
    shuffled=scattered.copy();rng.shuffle(shuffled)
    assert shuffled!=scattered
    return sheet,[adjacent,scattered,shuffled]
def data(i,kind):
    sheet,choices=records(i)
    positions=choices[kinds.index(kind)]
    gold=[[sheet[j][0],sheet[j][2]]for j in positions]
    assert len({e[1]for e in gold})==32
    return positions,gold
def valid_answer(gold):
    return '\n'.join(str(k)+':'+str(v)for k,v in gold)
def score(text,gold):
    matched=[[int(a),int(b)]for a,b in re.findall(r'(?<!\d)(\d{4})\s*[:：]\s*(\d{6})(?!\d)',text)]
    # One credit per requested key. Duplicates do not earn a second credit and
    # ambiguous values invalidate the entry when the order is restored by the client.
    given={}
    for k,v in matched:given.setdefault(k,[]).append(v)
    restored=[given.get(k)==[v]for k,v in gold]
    bypos=[j<len(matched)and matched[j]==item for j,item in enumerate(gold)]
    byid=[j<len(matched)and matched[j][0]==item[0]for j,item in enumerate(gold)]
    return dict(items=matched,order_hits=sum(bypos),id_hits=sum(byid),restored_hits=sum(restored),
                exact=int(text.strip()==valid_answer(gold)),ordered=int(matched==gold),
                reorder=int(all(restored)and len(matched)==32))
def make(i,kind,code):
    sheet,_=records(i);positions,gold=data(i,kind)
    intro='以下是网络巡检记录，单号和上行量均为整数。按末尾给出的单号顺序逐行摘录对应的上行量。只输出32行，每行格式为四位单号、英文冒号、六位上行量，不要单位、空格、标题或代码框。'
    detail='\n'.join('单%d %s区 上行%dKB'%line for line in sheet)
    ask='请按以下顺序摘录，注意保持次序。只输出单号和对应的上行量。\n'+' '.join(str(k)for k,v in gold)
    return '批号'+code+'\n'+intro+'\n'+detail+'\n'+ask
def request(i,kind):
    import measure as m
    head,tail=m.wrap()
    plain=make(i,kind,'')
    n=7808-len(head)-len(tail)-len(m.encode(plain))
    assert n>=1,(n,len(head),len(tail),len(m.encode(plain)))
    code=hashlib.sha256(('batch'+str(i)).encode()).hexdigest()
    digits=''.join(str(int(x,16)%10)for x in code)
    text=make(i,kind,(digits*(n//64+1))[:n])
    ids=head+m.encode(text)+tail
    positions,gold=data(i,kind)
    assert len(ids)==7808 and len(m.encode(valid_answer(gold)))==383
    return ids,text,positions,gold
def invoke(work,salt,start):
    import measure as m
    i,kind,(prompt,text,pos,gold)=work
    ts=m.now();out=[];finish=None;events=[]
    b=dict(prompt=prompt,stream=True,stream_interval=1,return_token_ids=True,max_tokens=384,temperature=0,ignore_eos=False,cache_salt=salt)
    with m.post('/v1/completions',b,True)as r:
        for line in r.iter_lines(chunk_size=8192):
            if not line.startswith(b'data: ')or line.endswith(b'[DONE]'):continue
            event=json.loads(line[6:])
            for piece in event['choices']:
                rids=piece.get('token_ids')or[]
                if rids:
                    out.extend(rids);events.append([len(rids),m.now()-ts])
                if piece.get('finish_reason'):finish=piece['finish_reason']
    done=m.now()
    assert 0<len(out)<=384 and finish in ('length','stop')
    answer=m.tok.decode(out,skip_special_tokens=True)
    return dict(sheet=i,kind=kind,positions=pos,gold=gold,s=len(prompt),q=m.sha(prompt),text_sha=m.sha(text),offset=ts-start,
                done=done-start,n=len(out),a=m.sha(out),ids=out,answer=answer,events=events,finish=finish,counts=score(answer,gold))
def run(tag):
    import measure as m
    from concurrent.futures import ThreadPoolExecutor
    m.boot(tag)
    assert m.meta['cards']==list(range(4,10)) and m.meta['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    materials={(i,mode):request(i,mode)for i in range(16)for mode in kinds}
    for (i,mode),(prompt,text,pos,gold)in materials.items():
        if i==0:assert m.chatid(text)==prompt
    m.req(m.prom(('meter235','warm'),2048),64,cache_salt=m.sha('meter_warmup'))
    with (m.dest/'meter.jsonl').open('x',buffering=1)as f,ThreadPoolExecutor(16)as pool:
        for batch in range(6):
            rep=batch//3;phase=batch if rep==0 else 5-batch
            jobs=[(i,kinds[(i+phase)%3])for i in range(16)]
            if rep:jobs.reverse()
            prepared=[(i,mode,materials[i,mode])for i,mode in jobs]
            salt=m.sha(('reading-lookup',batch))
            before=m.stats();start=m.now()
            rows=list(pool.map(lambda work:invoke(work,salt,start),prepared))
            elapsed=m.now()-start
            change=m.diff(before)
            assert change['request_success_total']==16 and change.get('prefix_cache_hits_total',0)==0
            print(json.dumps(dict(batch=batch,rep=rep,salt=salt,sec=elapsed,delta=change,rows=rows),separators=(',',':')),file=f)
            print(tag,batch,round(elapsed,2),change.get('num_preemptions_total',0),sum(x['n']for x in rows),
                  [sum(x['counts'][k]for x in rows)for k in ('exact','ordered','reorder','restored_hits')],flush=True)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
