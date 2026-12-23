"""Re-hash local model inputs. The scan excludes training code and files not used at inference."""
from pathlib import Path
import sys,argparse,os,hashlib,json,concurrent.futures as cf
def directory(code):
    if code=='markov':return Path('models')
    if code.isupper():
        return Path(os.environ[code])
    return Path('models')/code
def inputs(code):
    root=directory(code)
    if code=='markov':return [root/'block_markov.pt']
    return sorted(q for q in root.iterdir()if q.is_file()and q.name!='crc32.txt' and q.name.endswith(('.safetensors','.model','.json','.jinja','.txt')))
def fingerprint(f):
    before=f.stat()
    with f.open('rb')as h:top=hashlib.file_digest(h,'sha256').hexdigest()
    after=f.stat()
    if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns:raise RuntimeError('扫描时文件被修改 '+f.name)
    return dict(name=f.name,bytes=before.st_size,sha256=top)
def collect(code,workers,previous=None):
    files=inputs(code)
    def run(path):
        if previous and path.name in previous:
            item=previous[path.name]
            assert item['bytes']==path.stat().st_size
            return dict(name=path.name,bytes=item['bytes'],sha256=item['sha256'])
        return fingerprint(path)
    with cf.ThreadPoolExecutor(workers)as pool:answer=list(pool.map(run,files))
    return answer
def verify(code,reference,workers):
    want=reference[code]
    found={x['name']:x for x in collect(code,workers)}
    diff=[w['name']for w in want if found.get(w['name'])!=w]
    more=set(found).difference(x['name']for x in want)
    if diff or more:raise ValueError((code,sorted(diff),sorted(more)))
    print(code,'通过',len(want),'个文件，共',sum(x['bytes']for x in want),'字节')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('names',nargs='*');p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    base=Path(__file__).resolve().parents[1]
    root=Path(os.environ.get('ARCHIVE',base))
    inventory=root/'raw/inventory/files.json'
    if not inventory.is_file():p.error('找不到归档清单。请在准备的独立目录中先执行 source env/lab.sh')
    if args.names and 'ARCHIVE'not in os.environ:p.error('核对模型前需先按部署说明创建目录并执行 source env/lab.sh')
    data=json.loads(inventory.read_text())
    if not args.names:
        print('已归档的文件清单')
        for k,v in data.items():print(k,len(v),sum(x['bytes']for x in v))
    for k in args.names:verify(k,data,args.workers)
if __name__=='__main__':main()
