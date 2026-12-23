"""Paired requests on actual local task screenshots. Measure preprocessing, MM and prefix counters independently.
This is a serving microbenchmark, never added to the task completion count.
"""
import base64,io,requests,time,json,random,hashlib,sys,collections,os,re
from pathlib import Path
from PIL import Image
from time import perf_counter as now
def dig(x):return hashlib.sha256(x).hexdigest()
def image(p,w):
    z=now();im=Image.open(p).convert('RGB');pixels=im.size
    if w!=im.width:im=im.resize((w,round(w*im.height/im.width)),Image.Resampling.LANCZOS)
    f=io.BytesIO();im.save(f,format='PNG',compress_level=2);b=f.getvalue()
    s=base64.b64encode(b).decode('ascii')
    return ('data:image/png;base64,'+s,dict(source=dig(p.read_bytes()),pixels=pixels,digest=dig(b),count=len(b),chars=len(s),prep=1000*(now()-z)))
def run(name,port):
    s=requests.Session();s.trust_env=False
    url='http://127.0.0.1:'+str(port)
    def stats():
        r=s.get(url+'/metrics',timeout=12);r.raise_for_status()
        return {k:int(float(x))for k,x in re.findall(r'^vllm:((?:prefix_cache|mm_cache)_(?:hits|queries)_total)\{[^\n]*\} ([0-9.eE+-]+)',r.text,re.M)}
    def query(pre,post,b,salt):
        args=dict(model='lab',messages=[dict(role='user',content=[
            dict(type='text',text='Work on the visible spreadsheet or text document. Inspect the screen without acting. '+pre),
            dict(type='image_url',image_url=dict(url=b)),
            dict(type='text',text='List the first six commands visible in the toolbar, in order. Output the list only. Request '+post)])],
            max_tokens=16,ignore_eos=True,temperature=0,stream=True,stream_options={'include_usage':True},chat_template_kwargs=dict(enable_thinking=False),cache_salt=salt)
        before=stats();z=now();seen=None;ans='';use=None
        with s.post(url+'/v1/chat/completions',json=args,stream=True,timeout=130)as r:
            if not r.ok:raise RuntimeError((r.status_code,r.text[:170]))
            for line in r.iter_lines(chunk_size=1):
                if not line.startswith(b'data: ')or line.endswith(b'[DONE]'):continue
                q=json.loads(line[6:])
                if q.get('usage'):use=q['usage']
                for c in q['choices']:
                    x=c['delta'].get('content','')or ''
                    if x and not seen:seen=1000*(now()-z)
                    ans+=x
        elapsed=1000*(now()-z);after=stats()
        assert use['completion_tokens']==16 and seen is not None
        return dict(ttft=seen,ms=elapsed,n=use['prompt_tokens'],output=use['completion_tokens'],a=dig(ans.encode()),delta={k:v-before[k]for k,v in after.items()})
    cases=collections.defaultdict(list)
    for p in sorted(Path('app/desk/out/proofA_ref').glob('*/done.json')):
        row=json.loads(p.read_text());d=p.parent
        for a in sorted(d.glob('step*.png')):
            if a.name=='step0.png':continue
            if a.read_bytes()!=(d/'step0.png').read_bytes():
                cases[row['domain']].append((row['id'],d/'step0.png',a));break
    print({k:len(v)for k,v in cases.items()},flush=True)
    assert len(cases)==2 and min(map(len,cases.values()))>=4
    items=sum([v[:4]for v in cases.values()],[])
    jobs=[(uid,p,a,w)for uid,p,a in items for w in [768,960,1152,1440]]
    random.Random(18336).shuffle(jobs)
    with (Path('raw/desktop')/(name+'.jsonl')).open('x',buffering=1)as log:
        for i,(uid,p,a,w)in enumerate(jobs):
            salt=dig((name+str(i)).encode());new=dig((name+str(i)+'x').encode())
            variants=[('seed',p,salt,'A','1'),('tail',p,salt,'A','2'),('fresh',p,new,'A','2'),('head',p,salt,'B','2'),('update',a,salt,'A','2')]
            for lab,file,scope,pre,post in variants:
                data,meta=image(file,w);z=query(pre,post,data,scope)
                print(json.dumps(dict(id=uid,idx=i,width=w,view=file.name,kind=lab,**meta,**z)),file=log)
            print(i,uid[:8],w,z['delta'],flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
