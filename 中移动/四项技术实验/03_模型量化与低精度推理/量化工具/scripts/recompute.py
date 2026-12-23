"""Verify the archive then recompute all the numeric evidence in an isolated temporary directory."""
import tempfile,shutil,hashlib,subprocess,sys,json,os,csv,argparse
from pathlib import Path
HERE=Path(__file__).resolve()
SRC=HERE.parents[1]
def sha(file):
    with file.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',help='save new tables to this fresh directory')
    args=ap.parse_args()
    root=SRC.parent
    mf=root/'SHA256SUMS'
    if mf.is_file():
        lines=mf.read_text(encoding='utf-8').splitlines()
        for line in lines:
            wanted,path=line.split('  ',1)
            q=(root/path).resolve()
            if root not in q.parents or sha(q)!=wanted:raise ValueError('File mismatch '+path)
        print('Verified',len(lines),'files')
    with tempfile.TemporaryDirectory()as folder:
        copy=Path(folder)
        shutil.copytree(SRC/'scripts',copy/'scripts',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(SRC/'results',copy/'results')
        if (SRC/'replica').exists():shutil.copytree(SRC/'replica',copy/'replica')
        env=os.environ.copy();env.pop('PYTHONPATH',None)
        subprocess.run([sys.executable,'-B',str(copy/'scripts'/'evidence.py')],check=True,cwd=copy,env=env)
        d=copy/'derived';ref=SRC/'derived'
        if ref.is_dir():
            if {q.name for q in d.iterdir()}!={q.name for q in ref.iterdir()if q.suffix in ('.csv','.json')}:raise ValueError('Derived file list differs')
            for file in sorted(d.glob('*')):
                x=ref/file.name
                if sha(x)!=sha(file):
                    if file.suffix=='.json'and json.loads(file.read_bytes())==json.loads(x.read_bytes()):continue
                    if file.suffix!='.csv':raise ValueError(file.name)
                    import math
                    def parse(q):
                        with q.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
                    prev=parse(x);new=parse(file)
                    if len(prev)!=len(new):raise ValueError(file.name+' row count')
                    for i,(a,b)in enumerate(zip(prev,new)):
                        if len(a)!=len(b):raise ValueError(file.name+' columns')
                        for m,n in zip(a,b):
                            if m!=n and not math.isclose(float(m),float(n),rel_tol=1e-11,abs_tol=1e-12):raise ValueError((file.name,i,m,n))
            print('Recomputed tables match the archived values')
        if args.output:shutil.copytree(d,args.output)
        with (d/'qualification.csv').open(encoding='utf-8-sig')as f:
            for q in csv.DictReader(f):
                if (q['tag']in ('fit4','fit2','w4kv2','both9')and q['input']=='128'and q['output']=='128')or(q['tag']=='n7'and q['input']=='32768'):
                    print(q['tag'],q['B'],q['input'],q['output'],*(f"{100*float(q[k]):.3f}%"for k in ('gain','ceval','gsm')),q['judgement'])
if __name__=='__main__':main()
