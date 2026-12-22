"""Independent file, projection and run checks, plus the single-stream paired analysis."""
import hashlib,json,math,re,statistics as st
from pathlib import Path
from decimal import Decimal
R=Path(__file__).resolve().parents[1]/'results'
def need(ok,why):
    if not ok:raise ValueError(why)
def read(f):
    return json.loads((R/f).read_text(encoding='utf-8'))
def rows(f):
    p=R/f
    if not p.is_file():return []
    return [json.loads(t) for t in p.read_text(encoding='utf-8').splitlines()]
def opt(run):
    return dict(t.split('=',1)for t in (R/run/'args.txt').read_text(encoding='utf-8').splitlines() if '='in t)
def filehash(f):
    with (R/f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def group_methods():
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in rows('groupfit.jsonl'):
        grouped[r['name'],r['i'],r['ng']].append(r)
    agg=[];chosen={}
    for n in (1,2,4,8,16):
        group=[]
        for (mod,i,ng),candidates in sorted(grouped.items()):
            if ng!=n:continue
            need(len(candidates)==6,'six exponents')
            best=min(candidates,key=lambda z:z['fit8']+.25*z['fit16'])
            use=best['fit8']<=.035 and n in (2,4,8) and (i,mod)not in chosen
            if use:chosen[i,mod]=best
            group.append(dict(**best,selected=use))
        need(len(group)==55,'group candidate count')
        agg.extend(group)
    need(len(chosen)==44,'selected count')
    return agg,chosen
def run_inventory(strict):
    groups=group_methods()[1]
    out=[]
    eff=[(r['i'],r['name'],r) for r in rows('smooth.jsonl')]
    by={}
    for i,name,r in eff:
        v=r['fit8']+.25*r['fit16']
        if (i,name)not in by or by[i,name][0]>v:
            by[i,name]=(v,r['alpha'] if r['fit8']<=.035 else None)
    need(len(by)==256 and sum(v[1]is not None for v in by.values())==201,'adapter policy')
    by4={}
    for r in rows('aware.jsonl'):
        k=(r['i'],r['name'])
        if k not in by4 or r['fit']<by4[k]['fit']:by4[k]=r
    models={i:read('checkpoint_'+i+'.json')for i in ('dense','hybrid')}
    env=read('environment.json')
    need(filehash('ce_sources.json')==env['ceval_sha256'],'dataset source hash')
    need(filehash('calibration.safetensors')==(R/'calibration.sha256').read_text(encoding='utf-8').split()[0],'calibration table')
    for args in sorted(R.glob('*/args.txt')):
        tag=args.parent.name
        if tag in ('w8','tq'):continue
        start=args.parent/'startup.json'
        if not strict and not start.exists():continue
        s=opt(tag);arch='dense'if tag in ('d4','d8','db')else'hybrid'
        m=read(start)
        if tag.startswith('solo_') and strict:
            need(m['peak_sampled_running']==1 and m['sampled_intervals']>=10,tag+' sampled concurrency')
            need(read(args.parent/'client.json')['workers']==1,tag+' client concurrency')
        need(m['run']==tag==s['RUN'],tag+' id')
        need(m['started']==(tag not in ('skip','route')),tag+' startup')
        need(m['version']==env['engine_version'],tag+' engine')
        if m['started']:need(m['kv_gib']>0 and m['tokens']>0,tag+' KV')
        files={n:h for h,n in [l.split()for l in args.read_text(encoding='utf-8').splitlines()if '='not in l]}
        for name in ('config.json','model.safetensors.index.json'):
            need(files[name]==models[arch][name]['sha256'],tag+' '+name)
        w=s['WQ'];r=[]
        if w:
            cv=read(args.parent/'conversion.json');r=cv['records']
            need(cv['mode']==w and len(r)==(56 if arch=='dense' else 256),tag+' module count')
            need(len(set((z['i'],z['name']) for z in r))==len(r),tag+' unique layers')
            for z in r:
                k=(z['i'],z['name']);bits=z['b'];g=z['g'];size=z['n']*z['k']
                expected=4 if w in ('w4','d4','aware','g32','fit4') or (w=='mix'and 4<=z['i']<60 and k[1]=='mlp.gate_up_proj') else 8
                need(bits==expected and g==(z['k']if bits==8 else(32 if w in ('fit4','g32')else 64)),tag+' precision')
                need(z['code']==size*bits//8 and z['scale']==size//g*2,tag+' bytes')
                if s.get('GROUP_ACT') and k in groups:
                    need(z.get('ng')==groups[k]['ng'] and z['alpha']==groups[k]['alpha'] and by[k][1]is None,tag+' group activation')
                elif w.startswith('adapt'):
                    need(k in by and z['alpha']==by[k][1] and not z.get('ng'),tag+' alpha8')
                if w in ('aware','fit4'):need((z['alpha'] or 0)==by4[k]['alpha'],tag+' alpha4')
        if s.get('PROTECT')=='padded':
            acts=read(args.parent/'active.json')
            need(len(acts)==16,tag+' attention layers')
            protected=sorted(int(re.search(r'layers\.(\d+)\.',k)[1]) for k,v in acts.items()if v[1]=='FLASH_ATTN')
            need(protected==[47,51,55,59],tag+' protected list')
        out.append(dict(tag=tag,arch=arch,card=s['CUDA_VISIBLE_DEVICES'],w=w or 'BF16',
           kv=s['TQ']or'BF16',seed=s.get('RHT')or'',protect=s.get('PROTECT',''),fast=s.get('FASTKV',''),
           tile=s.get('LONGTILE',''),group_act=s.get('GROUP_ACT',''),native=s.get('NATIVE_MM',''),limit=32832 if s.get('EXTENDED')else 4608,budget=int(s.get('PREFILL') or 4608),
           calibration=s.get('CAL_TABLE',''),solo=s.get('SOLO',''),count=len(r),GiB=m['kv_gib'],block=m['block'],
           tokens=m['tokens'],state='成功'if m['started']else'启动失败'))
    facts={v['tag']:v for v in out}
    for tag,exp in [('ref10',315904),('q810',531456),('q410',643584),('rot10',566784),('joint10',953856),('padded',67968)]:
        need(facts[tag]['tokens']==exp,tag+' capacity discrepancy')
    return out
def serial(strict):
    statistics=[];differences=[];by_shard=[]
    for ds,n in [('ceval',1346),('gsm',1319)]:
        templates=rows('both9/'+ds+'.jsonl')
        runs={}
        for model,ref in [('orig','ref9'),('dual','both9'),('four','fit4')]:
            data=[None]*n;cards=set()
            for i in range(8):
                name='solo_'+model+'_'+str(i);offsets=list(range(i,n,8))
                if not strict and not (R/('solo_orig_'+str(i))/'args.txt').exists():break
                samples=rows(name+'/'+ds+'.jsonl')
                if not strict and len(samples)!=len(offsets):break
                need(len(samples)==len(offsets),name+' '+ds+' incomplete')
                setting=opt(name);origin=opt('solo_orig_'+str(i));template=opt(ref)
                need(setting.get('SOLO')==str(i)+'/8',name+' shard mismatch')
                for k in ['WQ','TQ','PROTECT','EXTENDED','RHT','FASTKV','LONGTILE','PREFILL','GROUP_ACT','NATIVE_MM']:
                    need(setting.get(k,'')==template.get(k,''),name+' preset '+k)
                card=setting['CUDA_VISIBLE_DEVICES'];cards.add(card)
                need(card==origin['CUDA_VISIBLE_DEVICES'],name+' instance')
                for pos,x in zip(offsets,samples):
                    y=templates[pos]
                    need(data[pos]is None and x['prompt']==y['prompt']and x['gold']==y['gold'],name+' prompt')
                    if ds=='ceval':
                        need((x['subject'],x['id'])==(y['subject'],y['id']),name+' item')
                        hit=x['pred']==x['gold']
                    else:
                        need(x['i']==pos+1 and 0<x['n']<=768,name+' item')
                        hit=x['pred']is not None and Decimal(x['pred'])==Decimal(x['gold'])
                    need(hit==x['hit'],name+' grade')
                    data[pos]=x
                by_shard.append(dict(dataset=ds,variant=model,run=name,card=card,shard=i,items=len(samples),passed=sum(x['hit']for x in samples)))
            if not all(data):continue
            need(len(cards)==8,model+' cards')
            runs[model]=data
            if 'orig'not in runs:continue
            base=runs['orig'];c=sum(x['hit']for x in data);d=sum(x['hit']for x in base)
            u=sum(x['hit']and not y['hit']for x,y in zip(data,base));v=sum(y['hit']and not x['hit']for x,y in zip(data,base))
            need(c-d==u-v,'net change')
            multi=rows(ref+'/'+ds+'.jsonl')
            for j,(x,y) in enumerate(zip(data,base)):
                if x['hit']==y['hit']:continue
                differences.append(dict(dataset=ds,variant=model,shard=j%8,ord=j+1,subject=x.get('subject','数学'),item=x.get('id',x.get('i')),
                    gold=x['gold'],original=y['pred'],retest=x['pred'],change='纠正'if x['hit']else'失分',prompt=x['prompt']))
            statistics.append(dict(dataset=ds,variant=model,N=n,before=d,after=c,corrected=u,broken=v,
                base_accuracy=d/n,accuracy=c/n,loss=(d-c)/d,slack=(d-1)//100-(d-c),
                ref=ref,batch_correct=sum(x['hit']for x in multi)if len(multi)==n else None,
                invalid=sum(x['pred']is None for x in data),truncated=sum(x.get('stop')=='length'for x in data)))
    return dict(single=statistics,single_flip=differences,shards=by_shard)
