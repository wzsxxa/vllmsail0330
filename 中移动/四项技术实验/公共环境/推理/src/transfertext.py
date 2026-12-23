"""Keep the two-step path frozen. Measure service work on new tickets and unedited GSM8K inputs.

Both settings always return exactly 64 tokens in the second part, even when an EOS token
is emitted earlier. Report those occurrences separately. These prefixes never earn scores.
"""
from pathlib import Path
import sys,os,hashlib,time,json,requests,concurrent.futures as cf
import measure as m
from buffer import buffered

def run(tag):
    requests.Response.iter_lines=buffered
    m.boot(tag)
    cfg=json.loads((Path(m.meta['cmd'][2])/'config.json').read_bytes())
    eos=cfg.get('text_config',cfg)['eos_token_id']
    # The template and decoding options are identical to the full answer run.
    raw=Path(os.environ['GSM']).read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    ds=[json.loads(line)for line in raw.splitlines()]
    assert len(ds)==1319
    order=sorted(range(1,len(ds)+1),key=lambda i:m.sha(('transfer-v1',i)))[:99]
    assert len(set(order))==99
    shapes=[(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)]
    m.speed('newticket',[(b,s,n,'report')for b,s,n in shapes],num=5,seed=38887)
    cursor=0
    with (m.dest/'mathprefix.jsonl').open('x',buffering=1)as f,cf.ThreadPoolExecutor(8)as pool:
        for rep in range(-1,10):
            # Alternate the within-round order, with one priming batch of either size.
            for b in ((1,8)if rep%2 else(8,1)):
                ids=order[cursor:cursor+b];cursor+=b
                prompts=[m.chatid(ds[i-1]['question']+'\n\nSolve this step by step. Keep the calculation brief. On the last line write #### followed by the numeric answer only, without units.')for i in ids]
                assert all(0<len(v)<1024 for v in prompts)
                before=m.stats()
                base=m.now()
                fresh=list(pool.map(lambda p:m.req(p,64),prompts))
                sec=m.now()-base
                data=dict(tag=tag,run='mathprefix',kind='gsm',b=b,rep=rep,n=64,qids=ids,ds=digest,eos=eos,
                          ts=time.time(),sec=sec,tps=64*b/sec,delta=m.diff(before),rows=fresh)
                print(json.dumps(data,separators=(',',':')),file=f)
                print(tag,'math',b,rep,round(data['tps'],2),sum(eos in z['ids']for z in fresh),flush=True)
    assert cursor==len(order)
if __name__=='__main__':run(sys.argv[1])
