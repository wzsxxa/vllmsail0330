"""Matched multi-turn retrieval. Compare native vLLM routing with affinity within the same live DP instance.
Only client-supplied job ID and token budgets participate in placement. Cache namespaces are isolated across trials.
"""
import concurrent.futures as cf,hashlib,math,json,random,re,sys,time
from pathlib import Path
import measure as m
from parallel13 import stats,diff,configs

def jobs(seed,rep,count,turns,profile):
    rng=random.Random(f'ledger-{seed}-{rep}')
    head,end=m.wrap()
    cases=[];references=[]
    for sid in range(count):
        length=[6144,3072,5120,4096][sid%4]
        # All questions in one session use one immutable work-order log.
        start=head+m.encode('日志批号 '+str(seed*10000+rep*100+sid)+'。按末尾问题核对当班各机房的上行量。逐行独立记录，不能用相邻行替代。\n')
        ref=[];p=start[:];seen=set()
        while True:
            i=1000+len(ref);val=rng.randrange(100000,1000000)
            if val in seen:continue
            seen.add(val)
            row=m.encode(f'单号{i} {rng.choice("北南西东")}区 上行{val}GB\n')
            if len(p)+len(row)>length-100:break
            ref.append((i,str(val)));p.extend(row)
        pad=m.encode('以下省略无关的值班记录。\n')
        p=(p+pad*40)[:length-96]
        assert len(p)==length-96
        targets=rng.sample(ref,turns);cases.append([])
        for turn,(target,ans) in enumerate(targets):
            suffix=m.encode(f'第{turn+1}次查询。请返回单号{target}的上行量。先单独写出六位数字，再换一行说明依据。\n')
            filler=m.encode(' ')*(96-len(end)-len(suffix));q=p+filler+suffix+end
            assert len(q)==length
            cases[sid].append((q,ans,target))
    result=[]
    for turn in range(turns):
        order=list(range(count));rng.shuffle(order)
        result.append([(sid,*cases[sid][turn]) for sid in order])
    return result
def schedule(mode,arr,saved,n):
    # Rank choice uses no decoded output, gold labels or elapsed times from a later round.
    if mode=='native':return {i:None for i,*_ in arr}
    if mode=='mod':return {i:i%2 for i,*_ in arr}
    if mode=='rotate' and saved:return {i:1-saved[i]for i,*_ in arr}
    assert mode in ('place','rotate')
    pressure=[0,0];chosen={}
    for i,p,_,_ in sorted(arr,key=lambda a:-len(a[1])):
        target=saved.get(i)
        if target is None:target=min(range(2),key=lambda r:(pressure[r],r))
        pressure[target]+=len(p)+16*n
        chosen[i]=target
    return chosen
def ask(url,i,p,n,rank,salt,start):
    m.thread.target=url
    body=dict(model='lab',prompt=p,stream=True,stream_interval=1,return_token_ids=True,max_tokens=n,temperature=0,ignore_eos=True,cache_salt=salt)
    hdr={} if rank is None else {'X-data-parallel-rank':str(rank)}
    ids=[];first=None;a=m.now()
    with m.sess().post(url+'/v1/completions',json=body,headers=hdr,stream=True,timeout=600)as r:
        if not r.ok:raise ValueError((r.status_code,r.text[:400]))
        for line in r.iter_lines(chunk_size=8192):
            if not line.startswith(b'data: ')or line.endswith(b'[DONE]'):continue
            for c in json.loads(line[6:])['choices']:
                z=c.get('token_ids') or []
                if z and not ids:first=m.now()
                ids.extend(z)
    end=m.now()
    assert len(ids)==n
    return dict(session=i,rank=rank,q=m.sha(p),s=len(p),a=m.sha(ids),n=len(ids),ids=ids,begin=a-start,ttft=1000*(first-a),e2e=1000*(end-a),end=end-start)
def run(tag,name,count,reps,seed,profile):
    hosts=configs([tag]);url=hosts[0][0]
    compare=profile=='one'
    assert ('--data-parallel-size'in hosts[0][1]['cmd']) != compare
    n=24;turns=4
    with cf.ThreadPoolExecutor(count)as pool,(Path('raw',tag,name+'.jsonl')).open('x',buffering=1)as file:
        for rep in range(-1,reps):
            task=jobs(seed,rep,count,turns,profile)
            modes=['native','place'] if profile!='skew'else ['native','mod','place']
            modes=modes[rep%len(modes):]+modes[:rep%len(modes)]
            if profile=='live' and count==8:
                from itertools import permutations
                modes=list(permutations(('native','place','rotate')))[rep%6]
            if compare:modes=['native']
            for mode in modes:
                saved={};allrows=[];secs=[];deltas=[]
                for t,arr in enumerate(task):
                    salt=m.sha((name,seed,rep,mode,t if profile=='cold'else -1))
                    before=stats(hosts);a=m.now()
                    owner=schedule(mode,arr,saved,n)
                    futures=[pool.submit(ask,url,i,p,n,owner[i],m.sha((salt,i)),a)for i,p,g,q in arr]
                    rows=[f.result()for f in futures];sec=m.now()-a
                    deltas.append(diff(hosts,before,count)[0])
                    secs.append(sec)
                    for (_,_,ans,target),z in zip(arr,rows,strict=True):
                        sid=z['session'];saved[sid]=owner[sid]
                        text=m.tok.decode(z['ids'],skip_special_tokens=True).strip()
                        code=re.match(r'^(\d{6})(?!\d)',text)
                        z.update(turn=t,gold=ans,number=target,pred=code[1]if code else '',hit=bool(code and code[1]==ans))
                    allrows.extend(rows)
                obj=dict(tag=tag,mode=mode,rep=rep,seed=seed,profile=profile,sec=sum(secs),times=secs,delta=deltas,rows=allrows,
                        tps=n*len(allrows)/sum(secs))
                print(json.dumps(obj,separators=(',',':')),file=file)
                print(name,rep,mode,round(obj['tps'],2),[round(z,2)for z in secs],sum(r['hit']for r in allrows),
                       [int(r.get('prefix_cache_hits_total',0)) for r in deltas],flush=True)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]),sys.argv[6])
