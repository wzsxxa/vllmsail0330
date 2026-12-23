"""Replay just the original-service records of the early crossover experiments."""
import os,sys,json,subprocess as sp,argparse,contextlib
from pathlib import Path
from desktop import screen,service,desk,validate,read,app,home,manifest,cards
def run(phase,card,rounds,port,dry):
    if not dry:validate()
    archive=Path(os.environ['ARCHIVE'])/'raw/desktop'if not dry else app
    cfg={'transfer':('slides_agent','ijudge'),'cross':('both_apps','fullscore'),'flex':('flexible','fullscore'),'scope':('scopeedit','fullscore')}
    runner,judge=cfg[phase]
    flags=['--mm','--length','24576','--budget','8192','--mem','.88','--nseq','4','--limit-mm-per-prompt','{"image":6,"video":0}']
    for letter in rounds:
        name=phase+letter;tag='original_'+name
        number=port+int(letter=='B')
        source=archive/(name+'.json')
        suffixes=['_ref','_opt']if phase=='transfer'else['_raw','_ui']
        labels=[name+v for v in suffixes]
        tasks=[row for row in read(source)if row[0] in labels]
        assert len({r[2]for r in tasks})==1
        for row in tasks:row[2]=number
        n=35 if phase=='transfer'else 91
        assert len(tasks)==2*n and len({(x[0],x[1])for x in tasks})==2*n
        assert len({x[1]for x in tasks})==n
        path=app/(tag+'.json')
        if not dry:
            assert not any((home/'out'/x).exists()for x in labels)
            assert (app/source.name).read_bytes()==source.read_bytes()
            for p in [path,manifest/path.name]:
                with p.open('x')as f:json.dump(tasks,f,indent=1)
            path.chmod(0o644)
        with service(tag,card,number,flags,dry):
            print(name,len(tasks),runner,judge,*labels,flush=True)
            if dry:continue
            with screen():
                sp.run(desk+['agent',str(app/(runner+'.py')),str(path)],check=True)
            for lab,uid,*rest in tasks:
                if not (home/'out'/lab/uid/'done.json').is_file():raise RuntimeError('任务未完成，整轮不计分')
        score=os.environ.get('SCORE_PY',sys.executable)
        for script in [judge,'audit']+(['scopelog']if phase=='scope'else[]):
            sp.run([score,'app/'+script+'.py',*labels],check=True)
        if phase!='transfer':
            sp.run([score,'app/target_audit.py',name+'save',*labels],check=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('phase',choices=['transfer','cross','flex','scope']);a.add_argument('--card',type=cards,required=True)
    a.add_argument('--port',type=int,default=37501);a.add_argument('--rounds',choices=['A','B','AB'],default='AB')
    a.add_argument('--dry-run',action='store_true')
    opt=a.parse_args()
    if ','in opt.card or not 1024<=opt.port<65535:a.error('请指定一张设备卡和可用端口号')
    run(opt.phase,opt.card,opt.rounds,opt.port,opt.dry_run)
