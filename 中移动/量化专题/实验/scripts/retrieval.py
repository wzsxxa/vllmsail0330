"""Deterministic Chinese work-order retrieval. No real subscriber or operations data."""
import os,random,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def task(z):
    i,lines,pos=z
    rng=random.Random(60301+i)
    ids=rng.sample(range(1000,9999),lines+1)
    vals=rng.sample(range(100000,999999),lines+1)
    sites='东城 西郊 云山 星河 新桥 港湾 高新 南湖'.split()
    body=[]
    for j in range(lines):
        body.append(f'{ids[j]} | {rng.choice(sites)} | {vals[j]} | {rng.choice(["正常","转接","待复核"])}')
    at=(lines-1)*pos//100
    q=f'请从表格中检索状态编号，只返回对应的六位数字。\n工单 | 区域 | 状态编号 | 类型\n'+'\n'.join(body)+f'\n工单 {ids[at]} 对应的状态编号是？'
    return q,str(vals[at])
def run(dest,ids,post,sha,extended=False):
    def one(z):
        t,g=task(z);q=ids(t);assert len(q)<=(32820 if extended else 4590),len(q)
        with post('/v1/completions',prompt=q,temperature=0,max_tokens=10,return_token_ids=True) as f:
            r=json.load(f)['choices'][0]
        s=r['text'].strip()
        return dict(id=z[0],lines=z[1],pos=z[2],gold=g,pred=s,hit=s==g,prompt=sha(q),n=len(q))
    jobs=[(i*1000+p*10+j,i,p) for i in [32,112,224] for p in [5,50,95] for j in range(8)]
    if extended:jobs=[(i*1000+p*10+j,i,p) for i in [384,768,1536] for p in [5,50,95] for j in range(4)]
    # Each request is processed alone; a long input cannot be split by a concurrent request.
    with (dest/'retrieval.jsonl').open('x',buffering=1) as f:
        for j,job in enumerate(jobs):
            v=one(job)
            print(json.dumps(v,ensure_ascii=False),file=f)
            if j%8==0:print(job,v['n'],v['hit'],flush=True)
