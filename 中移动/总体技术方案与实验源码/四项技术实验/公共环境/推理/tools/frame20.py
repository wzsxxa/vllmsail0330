"""Fixed-output crossover on the first 91 frames of secondA_raw. No tools are invoked and no task is scored."""
import argparse,io,time,random,json,hashlib,base64,sys,itertools
from pathlib import Path
from time import perf_counter as now
from paired import service,cards
SIZES=(1440,960,640)
INSTRUCTION='Read the current desktop image. Name the visible office application and list the first six toolbar commands you can see. Do not perform any actions.'
SEED=376571
def digest(blob):return hashlib.sha256(blob).hexdigest()
def design(ids,letter):
    rng=random.Random(SEED)
    keys=sorted(ids);rng.shuffle(keys)
    perms=list(itertools.permutations(SIZES));rng.shuffle(perms)
    rows=[[uid,w]for j,uid in enumerate(keys)for w in perms[j%len(perms)]]
    return rows if letter=='A'else rows[::-1]
def encode(image,w):
    from PIL import Image
    start=now()
    view=image.resize((w,round(w*image.height/image.width)),Image.Resampling.BILINEAR)if w!=image.width else image
    buf=io.BytesIO();view.save(buf,format='PNG',compress_level=1)
    png=buf.getvalue();url='data:image/png;base64,'+base64.b64encode(png).decode('ascii')
    return url,dict(width=w,height=view.height,image_sha=digest(png),nbytes=len(png),prep_ms=(now()-start)*1000)
def counters(c,url):
    r=c.get(url+'/metrics',timeout=20);r.raise_for_status()
    out={}
    for row in r.text.splitlines():
        if row.startswith('vllm:') and '{' in row:
            k=row.split('{')[0][5:]
            if k in ('mm_cache_hits_total','prefix_cache_hits_total','request_generation_tokens_count','generation_tokens_total','prompt_tokens_total'):
                out[k]=float(row.rsplit(' ',1)[-1])
    return out
def request(c,url,img,salt):
    payload=dict(model='lab',messages=[dict(role='user',content=[dict(type='text',text=INSTRUCTION),dict(type='image_url',image_url=dict(url=img))])],
        max_tokens=16,ignore_eos=True,temperature=0,stream=True,stream_options={'include_usage':True},chat_template_kwargs={'enable_thinking':False},cache_salt=salt)
    usage=first=None;answer='';start=now()
    with c.post(url+'/v1/chat/completions',json=payload,timeout=150,stream=True)as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=1):
            if not line.startswith(b'data: ')or line.endswith(b'[DONE]'):continue
            x=json.loads(line[6:])
            if x.get('usage'):usage=x['usage']
            for choice in x['choices']:
                token=choice['delta'].get('content')or''
                if first is None and token:first=1000*(now()-start)
                answer+=token
    ms=(now()-start)*1000
    assert usage['completion_tokens']==16 and first and ms>=first
    return dict(first_ms=first,total_ms=ms,inputs=usage['prompt_tokens'],outputs=usage['completion_tokens'],
        response_sha=digest(answer.encode()),salt_sha=digest(salt.encode()))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',choices=['frameA','frameB','frameSmallA','frameSmallB'])
    p.add_argument('--card',type=cards,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args();tag=args.tag
    if ','in args.card:p.error('每次一张卡')
    opts=(['--mdl','MIDDLE']if 'Small'in tag else[])+['--mm','--budget','8192','--nseq','4','--length','24576','--mem','.88','--limit-mm-per-prompt','{"image":6,"video":0}','--mm-processor-cache-gb','0']
    if not args.dry_run:
        import requests
        from PIL import Image
        base=Path('raw/desktop');source='secondA_raw'
        inputs={row['id']:row for row in map(json.loads,(Path('raw/visits')/(source+'.jsonl')).read_bytes().splitlines())}
        images={}
        for uid,row in inputs.items():
            data=(Path('app/desk/out')/source/uid/'step0.png').read_bytes()
            assert digest(data)==row['steps'][0]['image_sha']
            im=Image.open(io.BytesIO(data)).convert('RGB');assert im.size==(1440,900)
            images[uid]=im
        assert len(images)==91
        table=design(images,tag[-1]);out=base/(tag+'.plan.json')
        with out.open('x')as f:
            json.dump(dict(created=time.time(),source=source,steps=table,seed=SEED,code=digest(Path(__file__).read_bytes()),
                question_sha=digest(INSTRUCTION.encode()),outputs=16),f,indent=1)
    with service(tag,args.card,args.port,opts,args.dry_run):
        if args.dry_run:return
        d=Path('raw')/tag;c=requests.Session();c.trust_env=False
        url='http://127.0.0.1:'+str(args.port)
        warm=[]
        for w in SIZES:
            frame,record=encode(images[table[0][0]],w)
            warm.append(dict(**record,**request(c,url,frame,tag+'-warm-'+str(w))))
        before=counters(c,url)
        with (d/'frames.jsonl').open('x')as f:
            for j,(uid,w)in enumerate(table):
                frame,record=encode(images[uid],w)
                value=request(c,url,frame,tag+'-'+str(j))
                print(json.dumps(dict(id=uid,frame=inputs[uid]['steps'][0]['image_sha'],**record,**value)),file=f,flush=True)
                if j%30==0:print(tag,j,flush=True)
        after=counters(c,url)
        result=dict(plan=digest(out.read_bytes()),samples=digest((d/'frames.jsonl').read_bytes()),ended=time.time(),before=before,after=after,warm=warm)
        with (d/'verified.json').open('x')as f:json.dump(result,f,indent=1)
        print('measured',tag,len(table),flush=True)
if __name__=='__main__':main()
