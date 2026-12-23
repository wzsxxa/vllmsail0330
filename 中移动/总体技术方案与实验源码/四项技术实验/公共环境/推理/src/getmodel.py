"""Fetch public checkpoint shards by HTTPS range, verify hashes from ModelScope."""
from pathlib import Path
import hashlib,json,concurrent.futures as cf,requests,threading,time,sys,os
model,dst=sys.argv[1:3]
base='https://www.modelscope.cn/'
url=base+'api/v1/models/'+model+'/repo/files?Revision=master&Recursive=true'
root=Path(dst)
root.mkdir(parents=True,exist_ok=True)
meta=root.parent/(root.name+'.json')
if not meta.exists():
    res=requests.get(url,timeout=45);res.raise_for_status()
    meta.write_text(json.dumps(res.json(),indent=1))
rows=json.loads(meta.read_text())['Data']['Files']
files={r['Path']:r for r in rows if '/'not in r['Path']and r['Type']!='tree'and r['Path'].endswith(('json','safetensors','txt','jinja','model','LICENSE'))}
def check(f):
    with f.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()==files[f.name]['Sha256']
local=threading.local()
def chunk(t):
    name,a,b=t
    out=root/(name+'.chunks')/str(a)
    if out.is_file()and out.stat().st_size==b-a:return
    if not hasattr(local,'conn'):local.conn=requests.Session()
    for i in range(10):
        try:
            u=base+'models/'+model+'/resolve/master/'+name
            if i>=2:u+='?dl=1&range='+str(a)
            with local.conn.get(u,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},timeout=(16,110),stream=True) as r:
                ok=(r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {a}-{b-1}/'))or(r.status_code==200 and a==0 and b==files[name]['Size'])
                if ok:
                    data=r.content
                    if len(data)==b-a:
                        out.write_bytes(data)
                        return
                if i in [0,4]:print(name,a,r.status_code,r.headers.get('Content-Range'),flush=True)
        except Exception as ex:
            if i in [0,4]:print('retry',name,a,str(ex)[:48],flush=True)
        time.sleep(1+i)
    raise ValueError(t)
step=16<<20
sequence=sorted(files.items(),key=lambda z:z[1]['Size'])
if os.getenv('REVERSE_DOWNLOAD')=='1':sequence.reverse()
with cf.ThreadPoolExecutor(int(os.getenv('PAR','18'))) as pool:
    for name,r in sequence:
        if os.getenv('REVERSE_DOWNLOAD')=='1':
            completed=sum(1 for f,v in sequence if (root/f).is_file())
            if len(sequence)-completed<=4:
                print('remaining files left for forward worker',flush=True);break
            if (root/(name+'.chunks')).exists():break
        f=root/name
        if f.exists()and check(f):continue
        print(name,r['Size'],flush=True)
        part=root/(name+'.chunks');part.mkdir(exist_ok=True)
        jobs=[(name,i,min(i+step,r['Size']))for i in range(0,r['Size'],step)]
        for k,_ in enumerate(pool.map(chunk,jobs)):
            if k%40==39:print(k+1,len(jobs),flush=True)
        with (root/(name+'.assembling')).open('wb')as stream:
            for _,a,b in jobs:stream.write((part/str(a)).read_bytes())
        (root/(name+'.assembling')).replace(f)
        if not check(f):raise RuntimeError('digest mismatch for '+name)
        for _,a,b in jobs:(part/str(a)).unlink()
        part.rmdir()
print('verified',model,len(files))
