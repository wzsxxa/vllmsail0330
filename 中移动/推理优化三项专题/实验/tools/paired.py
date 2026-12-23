"""Re-run matched measurements on an idle 810E. All paths relative to the new work directory."""
import os,sys,subprocess as sp,contextlib,json,time,hashlib,statistics,argparse,itertools
from pathlib import Path
here=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def check(q):
    if not q:raise RuntimeError('检查运行目录、模型路径及服务环境')
def validate(need_model=True,quality=False):
    check(here==Path.cwd()and(here/'.measurement-root').exists()and os.getenv('T')==str(here))
    if need_model:
        root=Path(os.environ['HYBRID'])
        original=read(Path(os.environ['ARCHIVE'])/'raw/s_ref/runner.json')
        for name,fp in original['checkpoint'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=fp:
                raise RuntimeError('检查点与报告使用的版本不同 '+name)
    if quality:
        for ds,env in [('ceval','CE'),('gsm','GSM')]:
            want=rows(Path(os.environ['ARCHIVE'])/f'raw/s_ref/{ds}.meta')[0]['digest']
            if hashlib.sha256(Path(os.environ[env]).read_bytes()).hexdigest()!=want:
                raise RuntimeError(ds+' 输入顺序或版本不同')
def cards(s):
    v=s.split(',')
    if not all(x.isdecimal()and str(int(x))==x for x in v)or len(set(v))!=len(v)or len(v)not in [1,2,4,8]:
        raise argparse.ArgumentTypeError('指定 1、2、4 或 8 张互不重复的卡')
    return s
def scope(s):
    if not s.isascii()or not s.replace('_','').isalnum():raise argparse.ArgumentTypeError('编号只允许字母、数字与下划线')
    return s
@contextlib.contextmanager
def service(tag,device,port,opts,dry=False):
    scope(tag);cards(device)
    if not 1024<=int(port)<=65535:raise ValueError('port')
    args=[sys.executable,'src/host.py',tag,device,'--port',str(port),*opts]
    print('启动',sp.list2cmdline(args),flush=True)
    out=Path('raw',tag);meta=out/'runner.json'
    if dry:
        yield
        return
    if out.exists():raise FileExistsError(out)
    with Path('logs',tag+'.start').open('x')as log:
        p=sp.Popen(args,stdout=log,stderr=sp.STDOUT)
        try:
            for _ in range(4500):
                if p.poll()is not None:raise RuntimeError(f'服务退出，检查 {log.name} 和 {out}/service.log')
                if meta.exists()and read(meta).get('ready'):break
                time.sleep(.5)
            else:raise TimeoutError(tag)
            yield
        finally:
            if p.poll()is None:
                if out.exists()and meta.exists()and read(meta).get('runner')==p.pid:(out/'STOP').touch()
                else:p.terminate()
                try:p.wait(timeout=135)
                except sp.TimeoutExpired:
                    p.terminate();p.wait(timeout=60)
def compare(t0,t1,n):
    a,b=[rows(Path('raw',tag,n+'.jsonl'))for tag in (t0,t1)]
    assert len(a)==len(b)>0
    for t in a,b:
        for r in t:
            assert len(r['rows'])==r['b'] and sum(x['n']for x in r['rows'])==r['b']*r['n']
    def batch(z):return tuple(z[k] for k in ['b','s','n','kind'])
    for x,y in zip(a,b):
        assert batch(x)==batch(y)and x['rep']==y['rep']
        assert [r['q']for r in x['rows']]==[r['q']for r in y['rows']]
    for key,g in itertools.groupby(zip(a,b),key=lambda xy:batch(xy[0])):
        group=[v for v in g if v[0]['rep']>=0]
        times=[statistics.median(v['b']*v['n']/v['sec']for v in h)for h in zip(*group)]
        print(n,*key,'%.3f → %.3f token/s   %+.2f%%'%(*times,100*(times[1]/times[0]-1)),flush=True)
def run(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('test',choices=['short','regular','buffer','edge','context','pool','priority','vision'])
    p.add_argument('id',type=scope);p.add_argument('cards',type=cards)
    p.add_argument('--port',type=int,default=29491);p.add_argument('--steps',type=int,choices=[2,3],default=2)
    p.add_argument('--quality',action='store_true');p.add_argument('--reverse',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(argv);n=a.test
    if n in ['context','pool','priority','vision']and(','in a.cards or a.quality):
        p.error('第二十章仅使用单卡，不混合文本判分')
    if not a.dry_run:validate(quality=a.quality)
    labels=[a.id+'_ref',a.id+'_opt']
    if n=='edge':labels.append(a.id+'_more')
    if not a.dry_run and any(Path('raw',tag).exists()for tag in labels):raise FileExistsError('试验编号已存在')
    for k in range(len(labels))[::(-1 if a.reverse else 1)]:
        tag=labels[k];params=[];work=[]
        if n=='context':
            params=['--length','65536','--budget','4096']+(['--kv4']if k else[])
            work=[['wire',*(['context']if k else['compare','context'])]]
        elif n=='pool':
            params=['--length','16384','--nseq','8','--kv-cache-memory-bytes','2147483648','--no-async-scheduling','--scheduler-cls','tracesched.TraceScheduler']+(['--kv4']if k else['--probe'])
            work=[['poolbench']]
        elif n=='priority':
            policy='priority'if k else'fcfs'
            params=['--nseq','4','--budget','2048','--probe','--scheduling-policy',policy]
            work=[['queues',policy]]
        else:
            if k:params=['--worker-cls','cworker.Fused','--spec',str(k+1 if n=='edge'else a.steps)]
            if n=='vision':
                params+=['--mm','--length','24576','--budget','8192','--nseq','4','--mem','.88','--limit-mm-per-prompt','{"image":6,"video":0}']
                work=[['vision']]
            else:
                work=[{'short':['measure','test'],'regular':['measure','regular'],'buffer':['buffer','3'],'edge':['edges']}[n]]
            if a.quality:work.append(['quality','both'])
        with service(tag,a.cards,a.port+k,params,a.dry_run):
            for mod,*args in work:
                cmd=[sys.executable,'-u','src/'+mod+'.py',tag,*args]
                if mod=='vision':
                    if not a.dry_run:input('视觉服务已就绪。完成本次桌面测试后按回车关闭该实例。')
                elif a.dry_run:print('测试',*cmd)
                else:sp.run(cmd,check=True)
    if not a.dry_run:
        for f in {'regular':['regular'],'short':['test'],'buffer':['regular','rep_b','rep_c'],'context':['context']}.get(n,[]):
            compare(*labels,f)
if __name__=='__main__':run()
