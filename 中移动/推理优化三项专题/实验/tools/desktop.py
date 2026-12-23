"""Replay frozen OSWorld office tasks on a private local desktop. Never edit the source files."""
from paired import *
from contextlib import ExitStack
import shutil,secrets,signal,shlex
app=here/'app';home=app/'desk'
manifest=here/'raw/desktop'
def identity():
    uid=int(os.getenv('LAB_UID','54193'))
    if uid<=0 or os.geteuid()!=0:raise PermissionError('请使用隔离容器内的管理账户启动，桌面进程单独降权')
    return uid
def stage():
    validate(False);uid=identity()
    sys.path.insert(0,str(app))
    import selection,imore
    if home.exists():raise FileExistsError('桌面已经存在，请使用新的测量目录')
    archive=Path(os.environ['ARCHIVE'])/'raw/desktop'
    catalog={}
    for key,mod in [('selection',selection),('transfer',imore)]:
        selected=mod.load();expected=read(archive/(key+'.json'))
        assert selected==expected,(key,'OSWorld 版本、任务或附件摘要不同')
        catalog[key]=selected
    if (here/'osworld').is_symlink()or(here/'osdata').is_symlink():raise RuntimeError('需使用独立的评测资源副本')
    for key in ['osworld','osdata','raw','logs']:(here/key).chmod(0o700)
    home.mkdir(mode=0o700);sources=home/'source';sources.mkdir(mode=0o700)
    for key,selected in catalog.items():
        (manifest/(key+'.json')).write_text(json.dumps(selected,ensure_ascii=False,indent=2))
        for r in selected['cases']:
            i=r['id'];c=selection.config(r['domain'],i)
            old=selection.src(i,c['config'][0]['parameters']['files'][0]['url'])
            d=sources/i;d.mkdir(mode=0o700)
            assert Path(r['name']).name==r['name']==Path(r['name']).as_posix()
            shutil.copyfile(old,d/r['name'])
            (d/'task.json').write_text(json.dumps(dict(name=r['name'],instruction=c['instruction'],domain=r['domain']),ensure_ascii=False))
    for f in list(home.rglob('*'))+[home]:os.chown(f,uid,uid)
    print('已核实任务与文件，已创建独立桌面',home)
desk=['bash','app/desk.sh']
def ready(cmd,procs):
    for _ in range(90):
        if any(p.poll()is not None for p in procs):raise RuntimeError('桌面服务退出，检查工作区日志')
        if sp.run(desk+cmd,stdout=sp.DEVNULL,stderr=sp.DEVNULL,timeout=12).returncode==0:return
        time.sleep(.5)
    raise TimeoutError(cmd)
@contextlib.contextmanager
def screen():
    assert home.stat().st_uid==identity()and not home.is_symlink()
    display=os.environ.get('LAB_DISPLAY',':157')
    assert display.startswith(':')and display[1:].isdecimal()
    if Path('/tmp/.X11-unix/X'+display[1:]).exists():raise FileExistsError('请另选空闲 DISPLAY')
    procs=[];pipe='lab'+secrets.token_hex(16)
    agent=['agent','-c','import bridge as b;b.connect()']
    def start(*args):
        with Path('logs','screen_'+args[0]+'.log').open('a')as log:
            procs.append(sp.Popen([*desk,*args],stdout=log,stderr=sp.STDOUT,start_new_session=True))
    try:
        start('server');ready(['xdpyinfo'],procs)
        start('wm');time.sleep(1.5)
        sp.run(desk+['agent','-c','from pathlib import Path; Path("pipe").write_text("'+pipe+'")'],check=True)
        start('office','--accept=pipe,name='+pipe+';urp;StarOffice.ComponentContext')
        ready(agent,procs)
        yield
    finally:
        if len(procs)==3:
            with contextlib.suppress(Exception):sp.run(desk+['agent','-c',agent[-1]+'.terminate()'],timeout=12,check=False)
        for proc in reversed(procs):
            if proc.poll()is None:
                proc.terminate()
                try:proc.wait(timeout=12)
                except sp.TimeoutExpired:proc.kill();proc.wait(timeout=10)
def evaluate(phase,devices,dry):
    double=phase in ['cross','flex','scope','check']
    if len(devices)!=(2 if double else 1):raise ValueError('卡数与试验不符')
    plans=[phase+x for x in ('ABC'if phase=='proof'else'AB')]
    runner,scorer={'proof':('visual','judge'),'watch':('assurance','judge'),'cross':('both_apps','fullscore'),'flex':('flexible','fullscore'),'scope':('scopeedit','fullscore'),'check':('scopeedit','fullscore')}[phase]
    opts=['--mm','--length','24576','--budget','8192','--mem','.88','--nseq','4','--limit-mm-per-prompt','{"image":6,"video":0}']
    def play(name):
        sched=app/(name+'.json');tasks=read(sched)
        if not dry:
            frozen=Path(os.environ['ARCHIVE'])/'raw/desktop'/sched.name
            assert sched.read_bytes()==frozen.read_bytes()
            shutil.copyfile(sched,manifest/sched.name)
        labels=list(dict.fromkeys(x[0]for x in tasks))
        if not dry and any((home/'out'/q).exists()for q in labels):raise FileExistsError('同次序的结果已存在')
        print(name,len(tasks),runner,*labels,flush=True)
        if dry:return
        sp.run(desk+['agent',str(app/(runner+'.py')),str(sched)],check=True,timeout=8*3600)
        for tag,uid,*_ in tasks:
            if not (home/'out'/tag/uid/'done.json').is_file():raise RuntimeError('缺少执行记录，整轮未进入评分')
        sp.run([os.getenv('SCORE_PY',sys.executable),'app/'+scorer+'.py',*sorted(labels)],check=True)
        sp.run([sys.executable,'app/audit.py',*labels],check=True)
        if phase in ('scope','check'):sp.run([sys.executable,'app/scopelog.py',*sorted(labels)],check=True)
        if phase=='scope':sp.run([sys.executable,'app/edit_review.py',name],check=True)
        if phase in ('scope','watch','flex','check'):
            mark='target'+name[-1] if phase=='watch'else name+'save'
            inspect=sorted(labels)
            if phase=='flex':
                if name.endswith('A'):return
                inspect=[phase+l+'_'+arm for l in ('A','B') for arm in ('raw','ui','joint')]
                mark='adaptive'
            sp.run([os.getenv('SCORE_PY',sys.executable),'app/target_audit.py',mark,*inspect],check=True)
    if phase=='check':
        opts=['--mdl','MIDDLE',*opts]
        if not dry:
            validate(False)
            cfg=read(Path(os.environ['ARCHIVE'])/'raw/acheckA/runner.json')
            for file,expected in cfg['checkpoint'].items():
                assert hashlib.sha256((Path(os.environ['MIDDLE'])/file).read_bytes()).hexdigest()==expected
    elif not dry:validate()
    with contextlib.nullcontext()if dry else screen():
        if not double:
            tag,port=('visionA',27512)if phase=='proof'else('toolsafe',37312)
            with service(tag,devices[0],port,opts,dry):
                for name in plans:play(name)
        else:
            for i,name in enumerate(plans):
                first,second=devices[::1-2*i]
                port={'cross':37201,'flex':37401,'scope':37501,'check':37601}[phase]+2*i
                with service('a'+name,first,port,opts,dry),service('b'+name,second,port+1,[*opts,'--worker-cls','cworker.Fused','--spec','2'],dry):play(name)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['stage','proof','watch','cross','flex','scope','check']);p.add_argument('--cards',type=cards)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.phase=='stage':
        if a.dry_run:print('核对两个公开任务清单，并向隔离账户提供任务说明和初始文件')
        else:stage()
    else:
        if a.cards is None:p.error('需指定 --cards')
        evaluate(a.phase,a.cards.split(','),a.dry_run)
