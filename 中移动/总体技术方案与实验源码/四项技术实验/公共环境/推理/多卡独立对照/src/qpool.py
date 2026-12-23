"""Fixed templates, greedy decode, natural stopping. Excludes answer key from input."""
import json,sys,os,hashlib,re,concurrent.futures as cf
from decimal import Decimal
from pathlib import Path
from time import perf_counter as now
import measure as m
from parallel13 import stats,diff,configs
def extract(s):
    a=re.fullmatch(r'####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)',s.strip().split('\n')[-1].strip())
    return str(Decimal(a[1].replace(',',''))) if a else None
def run(ds,count=None,workers=16,part=''):
    if ds=='ceval':
        path=Path(os.environ['CE'])
        cases=json.loads(path.read_text())
    else:
        path=Path(os.environ['GSM'])
        cases=[json.loads(r)for r in path.read_bytes().splitlines()]
    assert len(cases)==(1346 if ds=='ceval'else 1319)
    def one(idx):
        slot=idx%len(hosts);m.thread.target=hosts[slot][0]
        q=cases[idx]
        if ds=='ceval':
            text='请解答以下中文单项选择题。只输出正确选项的字母（A、B、C 或 D），不需要解释。\n'+q['question']+'\n'+'\n'.join(k+'. '+q[k]for k in 'ABCD')+'\n答案：'
            g=q['answer']
        else:
            text=q['question']+'\n\nSolve this step by step. Keep the calculation brief. On the last line write #### followed by the numeric answer only, without units.'
            g=extract(q['answer'])
        assert g is not None
        p=m.chatid(text)
        start=now()
        r=m.post('/v1/completions',dict(prompt=p,temperature=0,max_tokens=8 if ds=='ceval'else 768,return_token_ids=True)).json()['choices'][0]
        sec=now()-start;t=r['text'].strip()
        if ds=='ceval':pred=t if re.fullmatch('[ABCD]',t)else None
        else:pred=extract(t)
        return dict(i=idx+1,server=slot,id=q.get('id'),subject=q.get('subject','gsm'),s=len(p),n=len(r['token_ids']),q=m.sha(p),a=m.sha(r['token_ids']),gold=g,pred=pred,hit=pred is not None and (pred==g if ds=='ceval'else Decimal(g)==Decimal(pred)),stop=r['finish_reason'],sec=sec)
    meta=dict(tag=m.tag0,sources=tags,ds=ds,threads=workers,digest=hashlib.sha256(path.read_bytes()).hexdigest())
    prefix=ds+part;out=m.dest/(prefix+'.jsonl')
    ids=list(range(len(cases)if not count else min(count,len(cases))))
    if out.exists():
        seen=set(v['i']-1 for v in map(json.loads,out.read_text().splitlines()))
        ids=[i for i in ids if i not in seen]
    if not ids:return
    old=stats(hosts);start=now()
    with out.open('a',buffering=1)as f,cf.ThreadPoolExecutor(workers)as pool:
        hit=0
        for j,row in enumerate(pool.map(one,ids),1):
            hit+=row['hit'];print(json.dumps(row),file=f)
            if j%100==0 or j==len(ids):print(m.tag0,ds,j,hit,round(now()-start,1),flush=True)
    meta.update(n=len(ids),hit=hit,sec=now()-start,delta=diff(hosts,old,len(ids)))
    with (m.dest/(prefix+'.meta')).open('a')as f:print(json.dumps(meta),file=f)
if __name__=='__main__':
    tags=sys.argv[1].split(',')
    hosts=configs(tags)
    for ds in ['ceval','gsm']:
        run(ds,workers=int(sys.argv[2]))
