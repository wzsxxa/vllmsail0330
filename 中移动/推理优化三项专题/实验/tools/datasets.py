"""Fetch the public validation/test splits and verify the exact byte digests used by quality.py."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,hashlib,json,time,argparse,requests
from paired import validate,read,rows
def take(dest,url,expected):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file():
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=expected:raise ValueError('文件摘要不同 '+str(dest))
        return
    for k in range(5):
        try:
            r=requests.get(url,timeout=(16,100))
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest()!=expected:raise ValueError('源文件摘要已改变 '+str(dest))
            with dest.open('xb')as f:f.write(r.content)
            return
        except requests.RequestException:
            if k==4:raise
            time.sleep(2+k)
def main():
    validate(False)
    dest=Path('datasets')
    root=Path(os.environ['ARCHIVE'])/'raw'
    def expect(key):return rows(root/f's_ref/{key}.meta')[0]['digest']
    g=dest/'gsm8k/test.jsonl'
    take(g,'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl',expect('gsm'))
    assert len(rows(g))==1319
    print(g,expect('gsm'))
    meta=read(root/'inventory/ce_sources.json')
    def obtain(e):
        name,fp=e
        subject=name.split('/')[0]
        assert subject.replace('_','').isalnum()and name.endswith('.parquet')
        target=dest/'ceval'/(subject+'.parquet')
        take(target,'https://huggingface.co/datasets/ceval/ceval-exam/resolve/'+meta['revision']+'/'+name,fp)
        return target
    with ThreadPoolExecutor(5)as pool:parts=sorted(pool.map(obtain,meta['files'].items()))
    assert len(set(parts))==52
    import pyarrow.parquet as pq
    a=[dict(u,subject=x.stem)for x in parts for u in pq.read_table(x).to_pylist()]
    s=json.dumps(a,ensure_ascii=False).encode()
    if len(a)!=1346 or hashlib.sha256(s).hexdigest()!=expect('ceval'):raise RuntimeError('题目顺序或内容与试验不同')
    path=dest/'ceval/val.json'
    if not path.exists():path.write_bytes(s)
    assert s==path.read_bytes()
    print(path,expect('ceval'))
if __name__=='__main__':main()
