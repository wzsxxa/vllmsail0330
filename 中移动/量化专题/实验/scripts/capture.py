"""Eight deterministic prefill samples without business/user data."""
import os,json,random,hashlib
from pathlib import Path
def prepare(i):
    r=random.Random(21000+i);lines=[]
    for j in range(260):
        a,b,c=r.sample(range(100,999),3)
        site=['西城','东山','南湖','北林','建新','白石','中关','青松'][r.randrange(8)]
        if i%4==0:s=f'记录{j:03d}，{site}站点，工单号{a}-{b}，峰值带宽{c}兆，人工复核后转派至现场班组。'
        elif i%4==1:s=json.dumps(dict(zone=site,batch=j,down=a,up=b,code=c),ensure_ascii=False,separators=(',',':'))
        elif i%4==2:s=f'User: Does item {j} meet the limit of {a} units?\nAgent: The counter reads {b}, so it is {"within" if b<=a else "above"} the limit. Reference {c}.'
        else:s=f'第{j}项 | {site}区 | 原有{a}台 | 增补{b}台 | 回收{c}台 | 结余{a+b-c}台'
        lines.append(s)
    return "核对以下记录，按编号汇总并指出异常。\n"+'\n'.join(lines)
def run(ids,post):
    raw=Path(os.environ["Z"])/'raw';mark=raw/'switch'
    with (Path("results")/os.environ["RUN"]/'manifest.jsonl').open("w") as f:
        for i in range(8):
            n=2048 if i<4 else 4096
            tokens=ids(prepare(i))[:n]
            assert len(tokens)==n
            mark.write_text(f'{i} {n}')
            try:
                with post('/v1/completions',prompt=tokens,max_tokens=1,temperature=0) as r:t=json.load(r)
            finally:mark.unlink(missing_ok=True)
            if os.getenv('CAP')=='cal':
                num=len(list(raw.glob(f'{i}-*.cal')))
                assert num==256,num
                print(json.dumps(dict(i=i,n=n,sha=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),count=num)),file=f,flush=True)
                continue
            counts={k:len(list(raw.glob(f"{i}-*-{k}.pt"))) for k in 'aqgd'}
            print(i,counts)
            assert counts==dict(a=16,q=16,g=64,d=64)
            print(json.dumps(dict(i=i,n=n,sha=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),counts=counts)),file=f,flush=True)
