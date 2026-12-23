"""Score local artifacts with unmodified OSWorld file metrics. No answer files in the desktop account."""
from pathlib import Path
import sys,os,importlib.util,json,types,time,traceback,math,hashlib
from selection import src,config,digest
from collections import Counter
base=Path('osworld/desktop_env/evaluators/metrics')
def metric(name):
    key='desktop_env.evaluators.metrics.'+name
    spec=importlib.util.spec_from_file_location(key,base/(name+'.py'))
    m=importlib.util.module_from_spec(spec)
    sys.modules[key]=m;spec.loader.exec_module(m)
    return m
# Do not initialize an OCR network when using DOCX and spreadsheet file metrics.
# No selected case uses the screenshot-OCR metric. A call would stop the audit.
def noocr(*a,**kw):raise AssertionError('unexpected OCR for a local document')
if not importlib.util.find_spec('easyocr'):
    lazy=types.ModuleType('easyocr');lazy.Reader=noocr;sys.modules['easyocr']=lazy
for part in ('desktop_env','desktop_env.evaluators','desktop_env.evaluators.metrics'):
    ns=types.ModuleType(part);ns.__path__=[];sys.modules[part]=ns
utils=metric('utils')
mods={'libreoffice_writer':metric('docs'),'libreoffice_calc':metric('table')}
dat=Path('raw/desktop')
manifest=json.loads((dat/'selection.json').read_text())
def expect(uid,c):
    if c['type']=='rule':return c['rules']
    if c['type']=='local_file':
        p=Path('osworld')/c['path'];assert p.is_file();return str(p.resolve())
    assert c['type']=='cloud_file',c
    def one(u):
        p=src(uid,u);assert p.is_file()and p.stat().st_size>0
        return str(p.resolve())
    return list(map(one,c['path']))if type(c['path'])==list else one(c['path'])
def score(r,path):
    uid=r['id'];domain=r['domain'];conf=config(domain,uid)
    ev=conf['evaluator'];fn=ev['func'];many=type(fn)==list;join=ev.get('conj','and');vals=[]
    assert join in ['and','or']
    for i,name in enumerate(fn if many else[fn]):
        func=getattr(mods[domain],name)
        ecfg=ev.get('expected');opt=ev.get('options')
        if ecfg and many:ecfg=ecfg[i]
        if opt and many:opt=opt[i]
        params=[str(path.resolve())]+([expect(uid,ecfg)]if ecfg else [])
        val=float(func(*params,**(opt or {})))
        assert 0<=val<=1,(uid,name,val)
        vals.append(val)
        if join=='and' and val==0.0:return 0.,vals
        if join=='or' and val==1.0:return 1.,vals
    return (sum(vals)/len(vals) if join=='and' else max(vals)),vals
def run(dir):
    results=[];errors=[]
    rawdir=Path('app/desk/out')/dir
    for r in manifest['cases']:
        uid=r['id']
        if dir=='untouched':
            path=Path('app/desk/source')/uid/r['name']
            assert digest(path)==r['sha256']
        else:
            if not (rawdir/uid/'done.json').is_file():continue
            path=rawdir/uid/r['name']
        row=dict(id=uid,domain=r['domain'],test=dir)
        try:
            t=time.perf_counter()
            if dir!='untouched' and json.loads((rawdir/uid/'done.json').read_text())['status']=='unsupported':
                row['score'],row['components']=0.,[]
            else:row['score'],row['components']=score(r,path)if path.is_file()else(0.,[])
            row['judge_sec']=time.perf_counter()-t
            row['sha256']=digest(path)if path.is_file()else None
        except Exception as ex:
            errors.append(uid);traceback.print_exc()
            row['error']=type(ex).__name__
        results.append(row)
    target=dat/(dir+'.score.jsonl')
    target.write_text(''.join(json.dumps(x)+'\n'for x in results))
    print(dir,len(results),Counter(r.get('score')for r in results),len(errors),errors[:5],flush=True)
    return len(errors)
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
