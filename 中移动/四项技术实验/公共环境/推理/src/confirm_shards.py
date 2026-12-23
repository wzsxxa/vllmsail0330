"""Validate a complete checkpoint against the previously admitted per-shard headers.
Read-only over the model directory. Write only sizes, timings and content identities.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,hashlib,json,time,struct
def sha(b):return hashlib.sha256(b).hexdigest()
def audit(folder,record,out,wait=0):
    r=json.loads(record.read_text())
    assert sha((folder/'config.json').read_bytes())==r['config_hash']
    index=folder/'model.safetensors.index.json'
    assert sha(index.read_bytes())==r['index_hash']
    weights=json.loads(index.read_text())['weight_map']
    assert len(weights)==r['tensors']
    assert set(weights.values())=={row['file']for row in r['shards']}
    limit=time.monotonic()+wait
    finished=set()
    if out.exists():
        for line in out.read_text().splitlines():
            s=json.loads(line)
            assert s['complete']
            f=folder/s['file']
            assert f.stat().st_mtime_ns==s['mtime_ns']
            finished.add(f.name)
    def verify(x):
        f=folder/x['file']
        assert f.parent==folder and f.stat().st_size==x['pos']+x['head']
        ts=time.monotonic()
        info=f.stat();m=hashlib.sha256()
        with f.open('rb',buffering=0)as fp:
            b=fp.read(x['head'])
            assert struct.unpack('<Q',b[:8])[0]+8==len(b)
            h=sha(b);assert h==x['header_hash']
            d=json.loads(b[8:]);d.pop('__metadata__',None)
            assert len(d)==x['n'] and all(weights[k]==f.name for k in d)
            m.update(b)
            while block:=fp.read(8*2**20):m.update(block)
            if hasattr(os,'posix_fadvise'):os.posix_fadvise(fp.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        assert m.hexdigest()==x['remote_digest'] and info.st_mtime_ns==f.stat().st_mtime_ns
        return dict(file=f.name,bytes=info.st_size,mtime_ns=info.st_mtime_ns,head=len(b),tensors=len(d),header_hash=h,
                    sha256=m.hexdigest(),complete=True,seconds=time.monotonic()-ts)
    with out.open('a',buffering=1)as fp,ThreadPoolExecutor(3)as pool:
        while len(finished)<len(r['shards']):
            next_rows=[x for x in r['shards']if x['file']not in finished and(folder/x['file']).is_file()]
            if not next_rows:
                if time.monotonic()>=limit:raise TimeoutError('missing shards')
                time.sleep(4)
                continue
            for rec in pool.map(verify,next_rows):
                print(json.dumps(rec),file=fp)
                finished.add(rec['file'])
                print(len(finished),rec['file'],rec['bytes'],round(rec['seconds'],2),flush=True)
    print('Verified',len(finished),'shards and',len(weights),'tensor entries')
if __name__=='__main__':
    audit(*(Path(x)for x in sys.argv[1:4]),wait=int(sys.argv[4])if len(sys.argv)>4 else 0)
