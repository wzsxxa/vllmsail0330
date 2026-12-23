"""Freeze the eligibility rule before an agent reads any task. No reference answers are copied into the execution account."""
import json,hashlib,os,subprocess,shutil
from pathlib import Path
from urllib.parse import unquote,urlparse
from collections import Counter
base=Path('osworld/evaluation_examples')
def config(domain,uid):return json.loads((base/'examples'/domain/(uid+'.json')).read_text())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def src(uid,url):return Path('osdata')/uid/unquote(Path(urlparse(url).path).name)
def load():
    manifest=json.loads((base/'test_all.json').read_text())
    rows=[];skip=[]
    for domain in ('libreoffice_writer','libreoffice_calc'):
        for uid in manifest[domain]:
            j=config(domain,uid)
            conf=j['config'];ev=j['evaluator']
            es=ev.get('result',[]);es=es if type(es)==list else[es]
            reason=''
            if [t['type']for t in conf]!=['download','open']:reason='extra_environment_steps'
            elif len(conf[0]['parameters']['files'])!=1:reason='multiple_inputs'
            elif not es or ev.get('func')=='infeasible':reason='infeasible'
            elif any(t['path']!=conf[1]['parameters']['path']for t in es):reason='other_output'
            if reason:
                skip.append(dict(domain=domain,id=uid,reason=reason));continue
            spec=conf[0]['parameters']['files'][0]
            assert spec['path']==conf[1]['parameters']['path']
            f=src(uid,spec['url'])
            assert f.exists(),f
            rows.append(dict(domain=domain,id=uid,name=Path(spec['path']).name,sha256=digest(f),config_sha256=digest(base/'examples'/domain/(uid+'.json')),eligibility='single_input_in_place',metric=ev['func']))
    assert len(rows)==56
    return dict(origin='https://github.com/xlang-ai/OSWorld',revision=subprocess.check_output(['git','-C','osworld','rev-parse','HEAD']).decode().strip(),manifest='evaluation_examples/test_all.json',sha256=digest(base/'test_all.json'),total=sum(map(len,manifest.values())),cases=rows,skipped=skip)
if __name__=='__main__':
    full=load()
    path=Path('raw/desktop')
    path.mkdir(exist_ok=True)
    f=path/'selection.json';data=json.dumps(full,ensure_ascii=False,indent=2)
    if f.exists():assert f.read_text()==data
    else:f.write_text(data)
    print(Counter(r['domain']for r in full['cases']),Counter(r['reason']for r in full['skipped']))
    print(Counter(str(r['metric'])for r in full['cases']))
    print('manifest',digest(f))
    # The private office account receives only public instructions and input files.
    app=Path('app/desk')/'source'
    app.mkdir(exist_ok=True)
    for r in full['cases']:
        uid=r['id'];c=config(r['domain'],uid)
        srcpath=src(uid,c['config'][0]['parameters']['files'][0]['url'])
        dst=app/uid
        dst.mkdir(exist_ok=True)
        shutil.copyfile(srcpath,dst/r['name'])
        (dst/'task.json').write_text(json.dumps(dict(name=r['name'],instruction=c['instruction'],domain=r['domain']),ensure_ascii=False))
        for f in [*dst.iterdir(),dst]:os.chown(f,54193,54193)
    os.chown(app,54193,54193)
