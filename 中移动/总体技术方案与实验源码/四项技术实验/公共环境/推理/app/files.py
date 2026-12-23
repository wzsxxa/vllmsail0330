"""Download office task attachments only. Retain identifiers and content digests."""
from pathlib import Path
import sys,json,concurrent.futures as cf,hashlib,requests,urllib.parse as url,time
root=Path('osworld/evaluation_examples')
manifest=json.loads((root/'test_all.json').read_text())
target=Path('osdata');target.mkdir(exist_ok=True)
def task(case):
    app,uid=case
    record=json.loads((root/'examples'/app/(uid+'.json')).read_text())
    source=[]
    def scan(node):
        if isinstance(node,list):
            for x in node:scan(x)
        if isinstance(node,dict):
            for x in node.values():scan(x)
        if isinstance(node,str)and node.startswith('https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/'):source.append(node)
    scan(record.get('config',[]));scan(record.get('evaluator',{}))
    folder=target/uid
    folder.mkdir(exist_ok=True)
    summary=[]
    for u in dict.fromkeys(source):
        name=url.unquote(url.urlparse(u).path.split('/')[-1])
        if Path(name).name!=name or not name.lower().endswith(('.xlsx','.xls','.ods','.csv','.odt','.docx','.doc','.txt','.png','.jpg','.jpeg','.pdf','.pptx','.file','.odp','.json','.py')):continue
        f=folder/name
        if not f.is_file():
            for k in range(3):
                try:
                    with requests.get(u,stream=True,timeout=35)as r:
                        if r.status_code==404:break
                        if not r.ok or int(r.headers.get('Content-Length',0))>40*2**20:continue
                        buf=b''
                        for block in r.iter_content(1024*1024):
                            buf+=block
                            if len(buf)>40*2**20:break
                        if len(buf)>40*2**20:break
                        if buf[:20].lower().startswith(b'<!doctype html'):break
                        f.write_bytes(buf);break
                except Exception:time.sleep(3)
        summary.append(dict(name=name,url=u,bytes=f.stat().st_size if f.exists()else 0,sha256=hashlib.sha256(f.read_bytes()).hexdigest() if f.exists()else None))
    (folder/'_hash.json').write_text(json.dumps(summary,indent=2))
    return app,uid,len(summary),sum(1 for a in summary if a['bytes'])
with cf.ThreadPoolExecutor(10)as pool:
    for row in pool.map(task,[(app,uid)for app in sys.argv[1:]for uid in manifest[app]]):print(*row,flush=True)
