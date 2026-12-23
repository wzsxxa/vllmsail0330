"""Pin an ungated HF revision to its manifest and check every byte before using the draft."""
import requests,hashlib,sys,time,os,json,threading,concurrent.futures as cf
from pathlib import Path
model,dst=sys.argv[1:3]
folder=Path(dst);folder.mkdir(exist_ok=True)
manifest=folder.with_suffix('.json')
if not manifest.exists():
    r=requests.get('https://huggingface.co/api/models/'+model+'?blobs=true',timeout=60)
    r.raise_for_status();manifest.write_text(r.text)
info=json.loads(manifest.read_text())
assert info['id']==model
prefix='https://huggingface.co/'+model+'/resolve/'+info['sha']+'/'
def valid(row,path):
    if not path.is_file()or path.stat().st_size!=row['size']:return False
    with path.open('rb')as stream:
        if 'lfs'in row:return hashlib.file_digest(stream,'sha256').hexdigest()==row['lfs']['sha256']
        return hashlib.sha1(('blob '+str(row['size'])+'\0').encode()+stream.read()).hexdigest()==row['blobId']
local=threading.local()
def getchunk(args):
    name,l,r=args
    out=folder/(name+'.part')/str(l)
    if out.is_file()and out.stat().st_size==r-l:return
    if not hasattr(local,'s'):local.s=requests.Session()
    for i in range(8):
        try:
            url=prefix+name+('?download=true&part='+str(l)if i>1 else'')
            with local.s.get(url,headers={'Range':f'bytes={l}-{r-1}','Accept-Encoding':'identity'},timeout=(14,110),stream=True)as x:
                if x.status_code==206 and x.headers['Content-Range'].startswith(f'bytes {l}-{r-1}/')or x.status_code==200 and l==0 and r==length:
                    b=x.content
                    if len(b)==r-l:
                        out.write_bytes(b);return
                if i in (0,4):print('range',l,x.status_code,x.headers.get('Content-Range'),flush=True)
        except Exception as e:
            if i in (0,4):print('retry',l,type(e).__name__,flush=True)
        time.sleep(2+i)
    raise RuntimeError((name,l,r))
with cf.ThreadPoolExecutor(int(os.getenv('PAR',10)))as pool:
    for row in sorted(info['siblings'],key=lambda x:x['size']):
        name=row['rfilename'];length=row['size']
        if '/'in name or name not in ['config.json','model.safetensors','README.md']:continue
        file=folder/name
        if valid(row,file):continue
        print(name,length,flush=True)
        part=folder/(name+'.part');part.mkdir(exist_ok=True)
        step=16<<20
        tasks=[(name,l,min(length,l+step))for l in range(0,length,step)]
        for i,_ in enumerate(pool.map(getchunk,tasks)):
            if i%25==24:print(i+1,len(tasks),flush=True)
        with file.open('wb')as stream:
            for _,l,r in tasks:stream.write((part/str(l)).read_bytes())
        assert valid(row,file)
        for _,l,r in tasks:(part/str(l)).unlink()
        part.rmdir()
print('verified',model,info['sha'])
