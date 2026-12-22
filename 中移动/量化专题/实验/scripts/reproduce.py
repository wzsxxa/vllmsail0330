"""Stage and run one archived service setting outside the evidence tree. Never mutates archived runs."""
from pathlib import Path
import argparse,hashlib,os,shutil,sys,json,subprocess,concurrent.futures,time,re
from model_id import identify
from integrity import opt,read,need
root=Path(__file__).resolve().parents[1]
def fetch(url,local,sha):
    import requests
    if local.is_file():
        need(hashlib.sha256(local.read_bytes()).hexdigest()==sha,'wrong dataset file '+local.name)
        return
    for trial in range(4):
        try:
            r=requests.get(url,timeout=60)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest()==sha:
                local.write_bytes(r.content)
                return
        except requests.RequestException:
            if trial==3:raise
        time.sleep(1+trial)
    raise ValueError('source checksum changed: '+local.name)
def datasets(tests,z,download):
    if 'gsm'in tests:
        target=z/'test.jsonl'
        path=Path(os.environ.get('GSM',str(target))).expanduser().resolve()
        h=read('environment.json')['gsm_sha256']
        if path.is_file():
            need(hashlib.sha256(path.read_bytes()).hexdigest()==h,'GSM checksum')
            shutil.copyfile(path,target)
        else:
            need(download,'set GSM to test.jsonl or use --download')
            fetch('https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl',target,h)
    if 'ceval'in tests:
        dest=z/'ceval'
        dest.mkdir(exist_ok=True)
        if os.environ.get('CEVAL_JSON'):
            shutil.copyfile(os.environ['CEVAL_JSON'],dest/'val.json')
        else:
            need(download,'set CEVAL_JSON to the verified val.json or use --download')
            import pyarrow.parquet as pq
            meta=read('ce_sources.json')
            def get(item):
                name,digest=item
                path=dest/(name.split('/')[0]+'.parquet')
                url='https://huggingface.co/datasets/ceval/ceval-exam/resolve/'+meta['revision']+'/'+name
                fetch(url,path,digest)
            need(len(meta['files'])==52,'C-Eval file count')
            with concurrent.futures.ThreadPoolExecutor(4)as pool:list(pool.map(get,meta['files'].items()))
            data=[]
            for path in sorted(dest.glob('*.parquet')):
                data.extend(dict(r,subject=path.stem)for r in pq.read_table(path).to_pylist())
            need(len(data)==1346,'C-Eval row count')
            (dest/'val.json').write_text(json.dumps(data,ensure_ascii=False))
        need(hashlib.sha256((dest/'val.json').read_bytes()).hexdigest()=='847de2bb928b194e693cb2544f1db2252fdb871e683bc8f9a175ce06d5601f0c','C-Eval merged input mismatch')
def stage(args):
    tag=args.preset
    need(re.fullmatch('[A-Za-z0-9_-]+',tag)and(root/'results'/tag/'args.txt').is_file(),'unknown preset')
    run=opt(tag);arch='dense'if tag in ('d4','d8','db')else'hybrid'
    need(not run.get('CAP')and tag not in ('tq','w8','skip','route')and not run.get('PROBE')and not tag.startswith('pr'),'use dedicated debug commands for captures or failure reproductions')
    tests=args.tests
    need(len(tests)==len(set(tests))and not ('speed'in tests and ('longspeed'in tests or 'extended'in tests)),'duplicate tests')
    if 'longspeed'in tests or 'extended'in tests:need(run.get('EXTENDED'),'extended context required')
    if run.get('EXTENDED'):
        need(set(tests)<=set(['longspeed','extended','ceval','gsm']) and len(set(tests)&set(['longspeed','extended']))<=1,'select extended or longspeed, optionally followed by ceval or gsm')
    need(not({'quick','longspeed'}<=set(tests)or {'extended','retrieval'}<=set(tests)),'overlapping tests')
    if run.get('SOLO'):need(set(tests)<=set(['ceval','gsm']),'single-stream service preset takes quality tests')
    if arch=='dense':need(set(tests)<=set(['speed','quick','ceval']),'dense experiment only used speed and ceval')
    out=Path(args.output).expanduser().resolve()
    need(out!=root and root not in out.parents and not out.exists(),'choose a new path outside the records')
    ckpt=Path(args.model).expanduser().resolve()
    need(ckpt.is_dir(),'checkpoint not found')
    print('Checking the complete checkpoint manifest...',flush=True)
    got=identify(ckpt);expected=read('checkpoint_'+arch+'.json')
    changed=[f for f in expected if expected[f]!=got.get(f)]
    need(not changed,'non-matching checkpoint files '+str(changed))
    need(not any(f not in expected and f.endswith('.safetensors')for f in got),'extra weights in checkpoint')
    out.mkdir(parents=True);z=out/'runtime';z.mkdir()
    shutil.copytree(root/'scripts',out/'scripts',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    target=out/'results';target.mkdir()
    for file in ['smooth.jsonl','aware.jsonl','groupfit.jsonl','calibration.safetensors','calibration.sha256','ce_sources.json','environment.json','checkpoint_'+arch+'.json']:
        shutil.copyfile(root/'results'/file,target/file)
    datasets(tests,z,args.download)
    env=os.environ.copy()
    for k in ['WQ','CAP','TQ','RHT','PROTECT','EXTENDED','FASTKV','PROBE','LONGTILE','PREFILL','NATIVE_MM','GROUP_ACT','CAL_TABLE','TRACE','DENSE','COUNT','SOLO']:
        env.pop(k,None)
    for k in ['WQ','TQ','RHT','PROTECT','EXTENDED','FASTKV','LONGTILE','PREFILL','NATIVE_MM','GROUP_ACT','SOLO']:
        if run.get(k):env[k]=run[k]
    if arch=='dense':env['DENSE']='1'
    if run['WQ']in ('adapt','adapt2','aware','fit4'):env['CAL_TABLE']='1'
    env.update(Z=str(z),GSM=str(z/'test.jsonl'),MODEL=str(ckpt),CUDA_VISIBLE_DEVICES=str(args.card),PORT=str(args.port),RUN='repeat_'+tag,PYTHONPATH=str(out/'scripts')+os.pathsep+env.get('PYTHONPATH',''))
    cmd=['bash','scripts/run.sh',*tests]
    (out/'recipe.json').write_text(json.dumps(dict(preset=tag,tests=tests,card=args.card,port=args.port,model_files=len(expected),arch=arch),indent=1))
    print('Verified',len(expected),'files. Working directory',out,flush=True)
    if not args.prepare:
        subprocess.run(cmd,cwd=out,env=env,check=True)
        import record
        rec=record.start(z/'logs'/(env['RUN']+'.log'),env['RUN'])
        record.save(target/env['RUN']/'startup.json',rec)
        print('New results',target/env['RUN'])
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset',required=True,help='e.g. ref9, both9, fit2, xltune')
    p.add_argument('--output',required=True,help='empty new workspace outside the original tree')
    p.add_argument('--card',type=int,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--model',default=os.environ.get('MODEL'))
    p.add_argument('--tests',nargs='+',choices=['quick','speed','ceval','gsm','retrieval','extended','longspeed'],default=['quick'])
    p.add_argument('--download',action='store_true',help='download datasets needed for selected tests only')
    p.add_argument('--prepare',action='store_true',help='stage files only')
    a=p.parse_args()
    if a.card<0 or not 1024<=a.port<=65535 or not a.model:p.error('supply --model or MODEL, a card and a nonprivileged local port')
    stage(a)
if __name__=='__main__':main()
