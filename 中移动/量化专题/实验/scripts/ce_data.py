"""Retrieve only the public C-Eval validation split at the recorded revision."""
import hashlib,concurrent.futures,requests,time,json,os
from pathlib import Path
base='https://huggingface.co/'
rev="617524a00b307ff6f9933702f724131fe12ca7ce"
root=Path(os.environ['Z'])/'ceval';root.mkdir(exist_ok=True)
def get(name):
    dest=root/(name.split('/')[0]+'.parquet')
    for i in range(4):
        if dest.exists():break
        try:
            r=requests.get(base+'datasets/ceval/ceval-exam/resolve/'+rev+'/'+name,timeout=45)
            if r.content[:4]==b'PAR1':
                dest.write_bytes(r.content);break
            print(r.status_code,name,r.content[:50],flush=True)
        except Exception as e:print(type(e),name,flush=True)
        time.sleep(2+i)
    return name,hashlib.sha256(dest.read_bytes()).hexdigest()

if __name__=='__main__':
    meta=requests.get(base+"api/datasets/ceval/ceval-exam/revision/"+rev,timeout=35).json()
    names=sorted(x['rfilename'] for x in meta['siblings'] if "/val-" in x['rfilename'])
    assert len(names)==52
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        records=dict(pool.map(get,names))
    Path("results/ce_sources.json").write_text(json.dumps(dict(revision=rev,files=records),indent=2))
    import pyarrow.parquet as pq
    rows=[]
    for path in sorted(root.glob("*.parquet")):
        for row in pq.read_table(path).to_pylist():rows.append(dict(row,subject=path.stem))
    assert len(rows)==1346
    (root/'val.json').write_text(json.dumps(rows,ensure_ascii=False))
