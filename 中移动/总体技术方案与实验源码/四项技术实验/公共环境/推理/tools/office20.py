"""Replay a whole desktop crossover on a single original service per round, in a prepared workspace."""
import argparse,os,shutil,sys,subprocess as sp,hashlib
from pathlib import Path
from paired import validate,service,cards,read,here

def measure(kind,device,port,rounds,dry):
    extra=kind in ('second','renew')
    adapt=kind in ('resume','renew','verify','guard')
    if not dry:
        validate(False)
        if not (here/'app/desk/source').is_dir():raise RuntimeError('请先运行 python tools/desktop.py stage')
        root=Path(os.environ['ARCHIVE'])
        p=root/'桌面独立对照'
        for key in ('selection','transfer'):
            if read('raw/desktop/'+key+'.json')!=read(root/'raw/desktop'/(key+'.json')):raise RuntimeError(key)
        model=Path(os.environ['MIDDLE'if extra else'HYBRID'])
        for name,digest in read(p/'raw'/('one'+kind+'A')/'runner.json')['checkpoint'].items():
            if hashlib.sha256((model/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('模型摘要不符 '+name)
        # The registration code also records the version of the trace exporter.
        for name in ('audit.py','scopelog.py'):
            shutil.copyfile((p if adapt else root)/'app'/name,here/'app'/name)
        for file in (p/'app').glob('*.py'):
            if file.name not in ('audit.py','scopelog.py'):shutil.copyfile(file,here/'app'/file.name)
        shutil.copyfile(p/'tools/collect20.py',here/'tools/collect20.py')
        for file in (here/'app').glob('*.py'):file.chmod(0o644)
    opts=(['--mdl','MIDDLE']if extra else[])+['--mm','--budget','8192','--nseq','4','--length','24576','--mem','.88','--limit-mm-per-prompt','{"image":6,"video":0}','--mm-processor-cache-gb','0']
    py=sys.executable;score=os.environ.get('SCORE_PY',py)
    for k in rounds:
        tag=kind+k;number=port+int(k=='B')
        registration=[py,'app/'+('guardplan20.py'if kind=='guard'else 'confirm20.py'if kind=='verify'else 'revisit20.py'if adapt else 'plan20.py'),tag,str(number)]
        if dry:print('生成清单',*registration)
        else:
            sp.run(registration,check=True)
            for name,digest in read(p/'raw/desktop'/(tag+'.plan.json'))['code'].items():
                assert hashlib.sha256((here/'app'/name).read_bytes()).hexdigest()==digest, name
            plan=read('app/'+tag+'.json')
            original=read(p/'raw/desktop'/(tag+'.json'))
            assert [[*r[:2],*r[3:]]for r in plan]==[[*r[:2],*r[3:]]for r in original]
        with service('one'+tag,device,number,opts,dry):
            argv=[py,'-u','tools/collect20.py',tag,str(number),'one'+tag]
            if dry:print('运行',*argv)
            else:sp.run(argv,check=True,env=dict(os.environ,APP_ENTRY='guarded20.py'if kind=='guard'else 'repair20.py'if adapt else'field20.py'))
        if not dry:
            tags=sorted({r[0]for r in plan})
            for name in ['fullscore','audit','scopelog','target_audit']:
                sp.run([score,'app/'+name+'.py',*([tag+'save']if name=='target_audit'else []),*tags],check=True)
            sp.run([score,'app/rescore.py','--pattern',tag+'_*','--save','raw/desktop/'+tag+'.check.json'],check=True)
            sp.run([score,str(p/"tools/effects20.py"),tag],check=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('kind',choices=['field','second','resume','renew','verify','guard'])
    a.add_argument('--card',type=cards,required=True)
    a.add_argument('--rounds',choices=['A','B','AB'],default='AB')
    a.add_argument('--port',type=int,default=38101)
    a.add_argument('--dry-run',action='store_true')
    opt=a.parse_args()
    if ','in opt.card:a.error('每个桌面使用一张卡')
    if not 1024<=opt.port<=65534:a.error('端口超出范围')
    measure(opt.kind,opt.card,opt.port,opt.rounds,opt.dry_run)
