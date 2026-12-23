from pathlib import Path
import requests,zipfile,hashlib,json
model='zai-org/LongBench';rev='5e628be450b7e67fb7ae6e201bd6d8f7056f7672'
root=Path('models/bench');root.mkdir(exist_ok=True)
url=f'https://huggingface.co/datasets/{model}/resolve/{rev}/data.zip'
f=root/'data.zip'
if not f.exists():
    r=requests.get(url,timeout=110)
    r.raise_for_status();assert r.content[:2]==b'PK'
    f.write_bytes(r.content)
with zipfile.ZipFile(f)as z:
    print(z.namelist()[:36],flush=True)
    files={}
    for name in ['passage_retrieval_zh','passage_retrieval_en','multifieldqa_zh','2wikimqa','dureader']:
        b=z.read('data/'+name+'.jsonl');path=root/(name+'.jsonl')
        path.write_bytes(b)
        samples=list(map(json.loads,b.splitlines()))
        print(name,len(samples),list(samples[0].keys()))
        files[name]=dict(bytes=len(b),count=len(samples),sha256=hashlib.sha256(b).hexdigest())
    meta=dict(provider=model,revision=rev,url=url,digest=hashlib.sha256(f.read_bytes()).hexdigest(),files=files)
    Path('raw/inventory/longbench.json').write_text(json.dumps(meta,indent=1))
