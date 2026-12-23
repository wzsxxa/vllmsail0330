"""Run a finite sequence of tests. Only stops servers with our own runner file."""
import subprocess,sys,json,os,time
from pathlib import Path
import measure
def ctl(old):
    return json.loads((Path('raw')/old/'runner.json').read_text())
def stop(tag):
    p=Path('raw')/tag
    if 'rc'in ctl(tag):return
    (p/'STOP').touch()
    for _ in range(140):
        if 'rc'in ctl(tag):time.sleep(4);return
        time.sleep(1)
    raise TimeoutError(tag)
def wait(tag,name,size):
    target=Path('raw')/tag/(name+'.jsonl')
    for _ in range(5400):
        if target.exists()and len(target.read_text().splitlines())>=int(size):time.sleep(1);return
        if 'rc'in ctl(tag):raise RuntimeError(tag)
        time.sleep(1)
    raise TimeoutError(tag)
def series(args):
    for a in args:
        arr=a.split()
        tag=arr[0]
        vals=arr[1:]
        if tag.startswith('+'):
            tag=tag[1:]
            out=open('logs/'+tag+'.run','x')
            host=subprocess.Popen([sys.executable,'src/host.py',tag,*a.split(' | ')[0].split()[1:]],stdout=out,stderr=subprocess.STDOUT)
            vals=a.split(' | ')[1].split() if ' | 'in a else []
            for _ in range(600):
                if host.poll()!=None:raise RuntimeError(tag+' failed')
                if (Path('raw')/tag/'runner.json').exists():break
                time.sleep(.5)
        for s in vals:
            print(time.time(),tag,s,flush=True)
            op,*pars=s.split(':')
            if op=='wait':wait(tag,*pars)
            elif op=='stop':stop(tag)
            else:
                name='measure'if op=='time'else 'quality'if op=='qual'else op
                with open(f'logs/{tag}.{name}_'+'_'.join(pars)[:48],'a') as log:
                    subprocess.run([sys.executable,'-u',f'src/{name}.py',tag,*pars],stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':series(sys.argv[1:])
