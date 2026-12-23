"""Run the exact registered tasks on an isolated software desktop, serially within each round."""
import json,sys,time,os,subprocess as sp,hashlib,urllib.request
from pathlib import Path
from desktop import screen,desk
tag,port,runner=sys.argv[1:4]
base=Path('raw/desktop')
config=base/(tag+'.json')
d=Path('raw')/runner
def read(p):return json.loads(p.read_bytes())
def hashof(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ready():
    for i in range(640):
        if (d/'runner.json').is_file():
            s=read(d/'runner.json')
            assert 'rc'not in s,runner
            if 'ready' in s:
                assert s['port']==int(port) and '--speculative-config'not in s['cmd'] and '--worker-cls'not in s['cmd']
                return
        time.sleep(1)
    raise TimeoutError(runner)
def metrics():
    with urllib.request.urlopen('http://127.0.0.1:'+port+'/metrics',timeout=15)as r:
        return {x.split('{',1)[0][5:]:float(x.rsplit(' ',1)[-1])for x in r.read().decode().splitlines()
                if x.startswith('vllm:')and '{' in x and x.split('{')[0].endswith(('_total','_count'))}
def run():
    info=read(base/(tag+'.plan.json'))
    assert info['file']==hashof(config)==hashof(Path('app')/config.name)
    assert all(hashof(Path('app')/n)==f for n,f in info['code'].items())
    table=read(config);kinds=list(dict.fromkeys(x[0] for x in table))
    entry=os.getenv('APP_ENTRY','field20.py')
    assert entry in info['code']
    result=base/(tag+'.observed.json')
    assert not result.exists()
    start=time.time()
    with screen():
        print('desktop ready',tag,time.time(),flush=True)
        ready()
        warm=sp.check_output(desk+['agent',str((Path('app')/'prepare20.py').resolve()),port,
                                   *map(str,sorted({x[4]for x in table},reverse=True))])
        print('warmed',tag,warm,flush=True)
        first=metrics()
        seen=time.time()
        sp.run(desk+['agent',str((Path('app')/entry).resolve()),str((Path('app')/config.name).resolve())],check=True)
        end=time.time()
        last=metrics()
        missing=[(v[0],v[1])for v in table if not Path('app/desk/out',v[0],v[1],'done.json').exists()]
        if missing:raise ValueError(('not complete',missing))
        data=dict(tag=tag,service=runner,started=start,begin=seen,ended=end,sizes=json.loads(warm),plan=hashof(config),before=first,after=last)
        result.write_text(json.dumps(data,indent=1))
        print('finished',tag,len(table),end-seen,flush=True)
if __name__=='__main__':run()
