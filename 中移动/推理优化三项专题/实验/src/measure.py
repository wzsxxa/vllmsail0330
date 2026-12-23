"""Completion benchmark with disjoint request prefixes, paired loads and counter deltas."""
import concurrent.futures as futures,json,os,re,sys,time,hashlib,random,requests,statistics as st
from pathlib import Path
from time import perf_counter as now
from tokenizers import Tokenizer
from functools import lru_cache
import threading
def sha(v):return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
def boot(tag,block=True):
    global base,dest,meta,tok,tag0
    tag0=tag;dest=Path('raw')/tag
    for _ in range(2400):
        try:
            meta=json.loads((dest/'runner.json').read_text())
            if 'rc'in meta:raise RuntimeError(f'{tag} ended')
            if 'ready'in meta:break
        except (FileNotFoundError,json.JSONDecodeError):pass
        if not block:raise LookupError(tag)
        time.sleep(1)
    else:raise TimeoutError(tag)
    base='http://127.0.0.1:'+str(meta['port'])
    tok=Tokenizer.from_file(str(Path(meta['cmd'][2])/'tokenizer.json'))
thread=threading.local()
def sess():
    if not hasattr(thread,'s'):
        s=requests.Session();s.trust_env=False;thread.s=s
    return thread.s
def post(url,d=None,stream=False):
    r=sess().post(getattr(thread,'target',base)+url,json={'model':'lab',**(d or {})},stream=stream,timeout=600)
    if not r.ok:raise RuntimeError((r.status_code,r.text[:500]))
    return r
def chatid(t):
    return post('/tokenize',dict(messages=[dict(role='user',content=t)],add_generation_prompt=True,chat_template_kwargs=dict(enable_thinking=False))).json()['tokens']
def stats():
    r=sess().get(getattr(thread,'target',base)+'/metrics',timeout=30)
    r.raise_for_status()
    val={}
    for line in r.text.splitlines():
        if not line.startswith('vllm:'):continue
        name=line.split('{')[0][5:]
        if name.endswith('_total') and any(name.startswith(s)for s in ('prefix_cache_','spec_decode_','prompt_tokens_total','generation_tokens_total','num_preemptions','request_success')):
            pos=re.search(r'position="(\d+)"',line)
            if pos:name+='_'+pos[1]
            v=float(line.split()[-1])
            val[name]=val.get(name,0)+v
    return val
def diff(before):
    end=stats();return {k:round(end[k]-before.get(k,0),6) for k in end}
def req(p,n,stamped=True,**kw):
    b=dict(prompt=p,stream=True,stream_interval=1,return_token_ids=True,max_tokens=n,temperature=0,ignore_eos=True,**kw)
    ev=[];ids=[];start=now()
    with post('/v1/completions',b,True)as r:
        for line in r.iter_lines(chunk_size=1):
            t=now()
            if not line.startswith(b'data: ')or line.endswith(b'[DONE]'):continue
            for c in json.loads(line[6:])['choices']:
                new=c.get('token_ids')or[]
                if new:
                    ids.extend(new);ev.append((len(new),round(1000*(t-start),4)))
    end=now()
    assert len(ids)==n,(len(ids),n)
    row=dict(s=len(p),n=n,q=sha(p),a=sha(ids),ttft=ev[0][1],tpot=(ev[-1][1]-ev[0][1])/max(1,n-1),e2e=1000*(end-start),events=len(ev))
    if stamped:row.update(ids=ids,t=ev)
    return row
def encode(s):return tok.encode(s,add_special_tokens=False).ids
@lru_cache(maxsize=1)
def wrap():
    s='59437281';a=chatid(s);b=encode(s)
    j=next(i for i in range(len(a))if a[i:i+len(b)]==b)
    return a[:j],a[j+len(b):]
def prom(key,s,kind='report'):
    head,tail=wrap()
    unique=hashlib.sha256(str(key).encode()).hexdigest()[:10]
    ins={'report':'请根据以下巡检记录写一份网络故障分析报告，按现象、可能原因、验证方法展开，给出具体步骤。字数不少于 500 字。',
         'code':'请用 Python 实现日志解析、去重、按机房聚合及异常检测函数，给出类型标注、单元测试和异常处理。',
         'copy':'请逐行原样抄录以下数据，保留符号和数值，不写任何说明。一行也不要省略。',
         'math':'请根据以下业务记录，逐个计算各区域的传输占比、平均速率及异常占比，以完整计算过程说明原因和排查顺序。',
         'json':'继续按下列结构生成 50 条不同流水号的 JSON 工单，字段名和字段顺序必须一致，每行一条。'}[kind]
    a=head+encode(unique+'\n'+ins+'\n');n=s-len(a)-len(tail)
    assert n>0,(s,len(a))
    rng=random.Random(str(key))
    text=[]
    for j in range(n//15+5):
        room=rng.choice('东南西北');tx=rng.randrange(40,99);fail=rng.randrange(3,16)
        text.append(('{"id":%d,"机房":"%s区","数据量":%d,"异常":%d}'if kind=='json'else'工单%d %s区 上行%dGB 连接失败%d次')%(j+1,room,tx,fail))
    body=encode('\n'.join(text))
    assert len(body)>=n
    return a+body[:n]+tail
def speed(name,loads,num=5,seed=0,local=False):
    with (dest/(name+'.jsonl')).open('x',buffering=1)as out,futures.ThreadPoolExecutor(max_workers=32)as pool:
        for b,s,n,kind in loads:
            for rep in range(-1,num):
                keys=[(name,seed,b,s,n,kind,rep,i)for i in range(b)]
                ps=[prom(a,s,kind)for a in keys]
                before=stats()
                start=now();ans=list(pool.map(lambda p:req(p,n),ps));sec=now()-start
                row=dict(tag=tag0,run=name,seed=seed,b=b,s=s,n=n,kind=kind,rep=rep,ts=time.time(),sec=sec,tps=n*b/sec,delta=diff(before),rows=ans)
                print(tag0,name,b,s,n,kind,rep,round(row['tps'],3),flush=True)
                print(json.dumps(row,separators=(',',':')),file=out)
if __name__=='__main__':
    boot(sys.argv[1]);name=sys.argv[2]
    regular=[(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)]
    tables={'regular':[(b,s,n,'report')for b,s,n in regular],
        'style':[(1,512,128,x)for x in ('math','code','copy','json')],
        'test':[(1,128,128,'report'),(4,128,128,'report')],
        'strong':[(1,128,128,'report'),(8,128,128,'report'),(1,512,128,'code'),(1,512,128,'copy')],
        'group':[(b,512,128,'code') for b in (1,2,4,8,16)],
        'context':[(1,s,64,'report') for s in (512,2048,4096,8192,16384,32768)]}
    speed(name,tables[sys.argv[4]if len(sys.argv)>4 else name],int(sys.argv[3])if len(sys.argv)>3 else 5,int(sys.argv[5])if len(sys.argv)>5 else 0)
