"""Repeat the same GSM8K requests without changing the scoring rule.
Collect output shape diagnostics and candidate values, never send the answer key.
"""
import json,hashlib,re,sys,os,concurrent.futures as cf
from decimal import Decimal
from pathlib import Path
from time import perf_counter as now
from quality import extract
import measure as m
number=r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
def numeric(z):return str(Decimal(z.replace(',','')))
def inspect(t):
    end=t.strip().split('\n')[-1].strip()
    declared=extract(t)
    digits=list(re.finditer(number,t))
    last=numeric(digits[-1][0])if digits else None
    bare=end.replace('**','').replace(chr(96),'').strip()
    hit=re.fullmatch(r'####\s*\$?\s*('+number+r')\s*\$?[.。]?',bare)
    box=re.fullmatch(r'\\(?:boxed|fbox)\{('+number+r')\}[.。]?',bare.strip('$ '))
    pure=re.fullmatch(r'('+number+r')[.。]?',bare)
    if declared is not None:mode='exact';restored=declared
    elif hit:mode='marked';restored=numeric(hit[1])
    elif box:mode='box';restored=numeric(box[1])
    elif pure:mode='bare';restored=numeric(pure[1])
    elif '####' in end:mode='tail';restored=None
    elif '####' in t:mode='earlier';restored=None
    elif digits:mode='other';restored=None
    else:mode='absent';restored=None
    return dict(pred=declared,mode=mode,restore=restored,last=last,tail_chars=len(end),num_spans=len(digits))
def test():
    for line,out,rev in [('#### -0.25','exact','-0.25'),('  #### 2,845.16','exact','2845.16'),('**#### $19**','marked','19'),
                         ('45\\frac{1}{2}','other',None),('#### 1/2','tail',None),('#### 5 hours','tail',None),
                         ('#### 2\nThus, 4','earlier',None),('#### 2\n4','bare','4'),(r'$\boxed{24}$','box','24'),
                         ('','absent',None),('123 people took 4 days','other',None),('**42**','bare','42')]:
        r=inspect(line)
        assert (r['mode'],r['restore'])==(out,rev),(line,r)
def run(t,base):
    m.boot(t)
    old=sorted(map(json.loads,Path('raw',base,'gsm.jsonl').read_text().splitlines()),key=lambda x:x['i'])
    p=Path(os.environ['GSM'])
    cases=list(map(json.loads,p.read_bytes().splitlines()))
    assert len(old)==len(cases)==1319
    assert m.meta['checkpoint']==json.loads(Path('raw',base,'runner.json').read_text())['checkpoint']
    def one(i):
        sample=cases[i]
        text=sample['question']+'\n\nSolve this step by step. Keep the calculation brief. On the last line write #### followed by the numeric answer only, without units.'
        inputs=m.chatid(text)
        prior=old[i]
        assert prior['i']==i+1 and m.sha(inputs)==prior['q']and extract(sample['answer'])==prior['gold']
        start=now()
        res=m.post('/v1/completions',dict(prompt=inputs,temperature=0,max_tokens=768,return_token_ids=True)).json()['choices'][0]
        used=now()-start
        shape=inspect(res['text'])
        good=lambda z:z is not None and Decimal(z)==Decimal(prior['gold'])
        value=m.sha(res['token_ids'])
        return dict(i=i+1,id=None,q=prior['q'],a=value,old_a=prior['a'],same=value==prior['a'],subject='gsm',s=len(inputs),n=len(res['token_ids']),
                 gold=prior['gold'],**shape,hit=good(shape['pred']),restored_hit=good(shape['restore']),last_hit=good(shape['last']),sec=used,stop=res['finish_reason'])
    stats=m.stats();start=now()
    with (m.dest/'gsm.jsonl').open('x',buffering=1)as f,cf.ThreadPoolExecutor(16)as g:
        hits=0
        for row in g.map(one,range(1319)):
            print(json.dumps(row,allow_nan=False),file=f);hits+=row['hit']
            if row['i']%100==0:print(t,row['i'],hits,flush=True)
    meta=dict(tag=t,ds='gsm',base=base,n=1319,threads=16,hit=hits,sec=now()-start,digest=hashlib.sha256(p.read_bytes()).hexdigest(),delta=m.diff(stats))
    (m.dest/'gsm.meta').write_text(json.dumps(meta)+'\n')
if __name__=='__main__':
    test()
    if len(sys.argv)>1:run(*sys.argv[1:])
