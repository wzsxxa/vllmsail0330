"""Recalculate all report metrics from the numeric records. Python standard library only."""
import json,csv,sys,math,hashlib,gzip,statistics as st,collections,itertools,random
from decimal import Decimal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def rows(name):
    path=R/name
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.startswith('{')]
def settings(tag):
    file=R/tag/'args.txt'
    return dict(t.split('=',1) for t in file.read_text(encoding='utf-8').splitlines() if '=' in t) if file.is_file() else {}
def hw(tag):return settings(tag).get('CUDA_VISIBLE_DEVICES','')
def pctile(v,q):
    v=sorted(v);i=(len(v)-1)*q;a=int(i)
    return v[a]+(i-a)*(v[min(a+1,len(v)-1)]-v[a])
def group(r,key):
    m=collections.defaultdict(list)
    for x in r:m[key(x)].append(x)
    return m
def prompt_id(x):return hashlib.sha256(json.dumps(x).encode()).hexdigest()
def ck(condition,msg):
    if not condition:raise ValueError(msg)
def write_csv(to,name,rs):
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with (to/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
def identity(tag):
    s=settings(tag)
    return tuple(s.get(k,'')for k in ['WQ','TQ','RHT','PROTECT','EXTENDED','FASTKV','LONGTILE','PREFILL','GROUP_ACT','NATIVE_MM'])
def speed(tag,method='speed'):
    ck(method in ('speed','quick'),'timing method')
    a=rows(tag+'/'+method+'.jsonl')
    groups=group(a,lambda r:(r['b'],r['s'],r['n']))
    out={}
    for k,v in groups.items():
        if len(v)!=6:continue
        b,s,n=k
        ck([r['repeat']for r in v]==[-1,0,1,2,3,4],tag+' repeats')
        for r in v:
            ck(len(r['rows'])==b and abs(r['sec']*r['tps']-b*n)<1.e-6,tag+' output count')
            for i,q in enumerate(r['rows']):
                start=1000+i*3000+max(0,r['repeat'])*79
                ck(q['prompt']==prompt_id(list(range(start,start+s))),tag+' input identity')
                e=q['events']
                ck(len(e)==n and e==sorted(e),tag+' events')
                ck(abs(e[0]-q['ttft'])<.001 and abs((e[-1]-e[0])/(n-1)-q['tpot'])<.001 and e[-1]<q['e2e']+.001,tag+' response clock')
        out[k]=v[1:]
    return out
def event_stats(r):
    points=[x for a in r for x in a['rows']]
    t=[a['tps']for a in r]
    return dict(tps=st.median(t),tps_min=min(t),tps_max=max(t),sec=st.median(a['sec']for a in r),
       ttft=st.median(q['ttft']for q in points),tpot=st.median(q['tpot']for q in points),
       e2e=st.median(q['e2e']for q in points),p95=pctile([q['e2e']for q in points],.95))
def score(tag,base,ds):
    a=rows(tag+'/'+ds+'.jsonl');b=rows(base+'/'+ds+'.jsonl')
    n=1346 if ds=='ceval' else 1319
    if len(a)!=n or len(b)!=n:return
    if ds=='ceval':ck(len(set(x['subject']for x in a))==52,'52 subjects')
    for i,(x,y) in enumerate(zip(a,b)):
        ck(x['gold']==y['gold'] and x['prompt']==y['prompt'],tag+' prompt match')
        for q in [x,y]:
            if ds=='ceval':
                ck((x['subject'],x['id'])==(y['subject'],y['id']),tag+' C-Eval ids')
                right=q['pred']==q['gold']
            else:
                ck(q['i']==i+1 and 0<q['n']<=768,tag+' GSM ids')
                right=q['pred'] is not None and Decimal(q['pred'])==Decimal(q['gold'])
            ck(right==q['hit'],tag+' grade')
    u=sum(x['hit'] and not y['hit'] for x,y in zip(a,b))
    v=sum(y['hit'] and not x['hit'] for x,y in zip(a,b))
    c=sum(x['hit']for x in a);d=sum(y['hit']for y in b)
    ck(c==d+u-v,tag+' discordance check')
    return dict(dataset=ds,tag=tag,ref=base,N=n,before=d,after=c,corrected=u,broken=v,accuracy=c/n,base_accuracy=d/n,point_delta=(c-d)/n,loss=(d-c)/d,invalid=sum(x['pred'] is None for x in a),truncated=sum(x.get('stop')=='length' for x in a))
# Each row specifies the two speed runs, two C-Eval runs and two GSM8K runs.
# A missing full score pair never qualifies a configuration.
pairs=[
 ('八位权重','q810','ref10','q810','ref10','a8','base'),
 ('四位权重 G64','q410','ref10','q410','ref10','w4','base'),
 ('四八位混合权重','mix10','ref10','mix10','ref10','mix','base'),
 ('四位缓存','rot10','ref10','rot10','ref10','rot','base'),
 ('八位权重与四位缓存','joint10','ref10','joint10','ref10','joint','base'),
 ('四位权重 G32','g32','ref15','g32','ref15','g32','base'),
 ('输入感知四位','aware','ref11','aware','ref11','aware','base'),
 ('四位尺度重估','fit4','ref10b','fit4','ref10b','fit4','base'),
 ('四位重估复测','fit2','ref2','fit2','ref2','fit2','ref2'),
 ('四位重估与四位缓存','w4kv2','ref2','w4kv2','ref2','w4kv2','ref2'),
 ('自适应首版','adapt','ref11','adapt','ref11','adapt','base'),
 ('自适应八位','adapt2','ref14','adapt2','ref10','adapt2','base'),
 ('自适应八位复测','rep8','ref8','rep8','ref8','rep8','ref8'),
 ('自适应与四位缓存','adkv13','ref13','adkv13','ref13','adkv13','ref13'),
 ('联合配置及专用读取','f7','r7','f7','r7','f7','r7'),
 ('联合配置及专用读写','both9','ref9','both9','ref9','both9','ref9'),
 ('固定四位权重换卡复测','repeat_w4kv2','repeat_fit2','repeat_w4kv2','repeat_fit2','',''),
 ('统计表独立再部署','','','repeat_both9','r7','',''),
 ('保护四层','','','padded','ref10','',''),
 ('全注意力结构八位','d8','db','d8','db','',''),
 ('全注意力结构四位','d4','db','d4','db','',''),
 ('基线末轮复测','ref10b','ref10','ref10b','ref10','',''),
 ('扩展长度联合配置','xl2','xl0','','','',''),
 ('整段预填充对照','xlt3','xlb3','','','',''),
 ('扩展长度保护四层','xlp','xlr','','','',''),
 ('扩展长度专用读写','xlboth','xlbase','','','',''),
 ('扩展长度修改分块','xltune','xlref4','','','',''),
 ('分组激活分段预填充','gxl15','gref15','','','',''),
 ('分组激活整段预填充','gxl9','gref9','gxl9','gref9','gxl9','gref9'),
 ('整数库分段预填充','n11','nref11','','','',''),
 ('整数库整段独立复核','n10','nref10','','','',''),
 ('整数库整段预填充','n7','nref7','n7','nref7','n7','nref7')]
def collect(strict=True):
    buckets={k:[]for k in ['qualification','throughput','rounds','score','retrieval','profiles','cache']}
    lookup={}
    for label,t,b,c,cb,g,gb in pairs:
        z={}
        for ds,name,ref in [('ceval',c,cb),('gsm',g,gb)]:
            if not name:continue
            row=score(name,ref,ds)
            if row is None:
                if strict:raise ValueError('Incomplete '+name+' / '+ds+' or '+ref)
                continue
            if t:ck(identity(t)==identity(name) and identity(b)==identity(ref),name+' configuration mismatch')
            z[ds]=row['loss'];buckets['score'].append(dict(label=label,card=hw(name),ref_card=hw(ref),**row))
        if not t:continue
        for tag in [t,b]:
            if tag in lookup:continue
            sp=speed(tag);lookup[tag]=sp
            if strict:ck(len(sp)==(3 if settings(tag).get('EXTENDED') else 6),tag+' cases missing')
            for k,rs in sp.items():
                fields=dict(tag=tag,card=hw(tag),B=k[0],input=k[1],output=k[2])
                buckets['throughput'].append(dict(**fields,**event_stats(rs)))
                for r in rs:buckets['rounds'].append(dict(**fields,repeat=r['repeat'],**event_stats([r])))
        if not lookup[t] or not lookup[b]:continue
        ck(hw(t)==hw(b),t+' speed baseline on different cards')
        for field in ['EXTENDED','PREFILL']:
            ck(settings(t).get(field,'')==settings(b).get(field,''),t+' budget mismatch')
        if strict:ck(set(lookup[t])==set(lookup[b]),t+' mismatched shapes')
        for k in lookup[t]:
            if k not in lookup[b]:continue
            s=event_stats(lookup[t][k])['tps'];r=event_stats(lookup[b][k])['tps']
            q=(s>=1.2*r and all(v<.01 for v in z.values()))
            buckets['qualification'].append(dict(label=label,tag=t,ref=b,card=hw(t),B=k[0],input=k[1],output=k[2],baseline=r,tps=s,gain=s/r-1,ceval=z.get('ceval'),gsm=z.get('gsm'),judgement=('同时满足' if q else '未同时满足') if len(z)==2 else '独立对照'))
    buckets['kv_fixed']=[]
    for mode,t,b in [('先浮点缓存','w4kv2','fit2'),('先四位缓存','repeat_w4kv2','repeat_fit2')]:
        if not lookup[t] or not lookup[b]:continue
        if not strict and not all((R/u/'startup.json').is_file()for u in [t,b]):continue
        ss,tt=[settings(u)for u in [b,t]]
        ck(ss['WQ']==tt['WQ']=='fit4'and ss['CAL_TABLE']==tt['CAL_TABLE']=='1'and tt.get('FASTKV')=='both'and not ss.get('TQ')and
           tt.get('TQ')=='turboquant_4bit_nc'and tt.get('RHT')=='1222', 'W4 paired configuration')
        read=lambda tag,key:json.loads((R/tag/(key+'.json')).read_text(encoding='utf-8'))
        ck(read(t,'conversion')['records']==read(b,'conversion')['records']==read('fit2','conversion')['records'],'fixed G32 conversion')
        a,c=[read(u,'startup')for u in [b,t]]
        ce=score(t,b,'ceval')
        if not ce:continue
        for k in lookup[t]:
            if k not in lookup[b]:continue
            x,y=[event_stats(lookup[u][k])['tps']for u in [b,t]]
            buckets['kv_fixed'].append(dict(order=mode,card=hw(t),base=b,tag=t,B=k[0],input=k[1],output=k[2],
                 cap0=a['tokens'],cap1=c['tokens'],increase=c['tokens']/a['tokens']-1,
                 tps0=x,tps1=y,gain=y/x-1,before=ce['before'],after=ce['after'],corrected=ce['corrected'],broken=ce['broken']))
    if strict:ck(len(buckets['kv_fixed'])==12,'two matched W4 sequences')
    buckets['kernel_match']=[]
    for t,b in [('n11','xltune'),('n10','xlt3')]:
        for k,run in lookup[t].items():
            for u,v in zip(run,lookup[b][k]):
                x,y=u['rows'][0],v['rows'][0]
                ck(u['repeat']==v['repeat']and x['prompt']==y['prompt'] and x['answer']==y['answer'],'vendor / custom fixed response '+t)
                buckets['kernel_match'].append(dict(tag=t,ref=b,input=k[1],output=k[2],repeat=u['repeat'],prompt=x['prompt'],answer=x['answer'],ref_answer=y['answer']))
    ck(len(buckets['kernel_match'])==30,'fixed response comparison coverage')
    for tag in ('longbf','w4kv2','repeat_w4kv2','repeat_fit2','longrot','longjoint','padded','adkv13','f7','both9','packed','repeat_both9','xl0','xlr','xl2','xlp','xlboth','xlbase','xltune','xlref4','gxl15','gref15','gxl9','gref9','n7','nref7','n11','nref11'):
        ext=bool(settings(tag).get('EXTENDED'))
        a=rows(tag+'/retrieval.jsonl');b=rows(('xl0' if ext else 'longbf')+'/retrieval.jsonl')
        if len(a)!=(36 if ext else 72):
            if strict:raise ValueError(tag+' retrieval missing')
            continue
        for x,y in zip(a,b):
            ck((x['id'],x['prompt'],x['gold'])==(y['id'],y['prompt'],y['gold']),tag+' retrieval inputs')
            ck(x['hit']==(x['pred']==x['gold']),tag+' retrieval score')
        for (s,p),rr in group(a,lambda x:(x['lines'],x['pos'])).items():
            buckets['retrieval'].append(dict(tag=tag,card=hw(tag),lines=s,pos=p,count=len(rr),minlen=min(y['n'] for y in rr),maxlen=max(y['n'] for y in rr),hit=sum(y['hit']for y in rr)))
    for t in ['pr0','pr8','pr4','pr1','pr2']:
        a=json.load(gzip.open(R/t/'kernels.json.gz'))
        for (k,),g in group(a,lambda x:(x['name'],)).items():
            buckets['profiles'].append(dict(tag=t,name=k,count4=len(g),count=len(g)/4,ms=sum(x['us']for x in g)/4000))
    for t in ('probe0','probe4','probep'):
        f=R/t/'allocation.json'
        if not f.exists() and not strict:continue
        a=json.loads(f.read_text(encoding='utf-8'));v=sum(q['quota']for q in a['groups'])
        buckets['cache'].append(dict(tag=t,length=a['length'],pool=a['blocks'],blocks=v,reported=a['blocks']*a['length']//v,quota='+'.join(str(q['quota'])for q in a['groups'])))
    import integrity
    buckets['inventory']=integrity.run_inventory(strict)
    buckets['groups']=integrity.group_methods()[0]
    buckets.update(integrity.serial(strict))
    if strict:
        for rec in buckets['cache']:
            ck(rec['reported']==integrity.read(rec['tag']+'/startup.json')['tokens'],'allocation / startup')
        q=rows('packed/quick.jsonl')
        ck(len(q)==12 and all(len(r['rows'][0]['events'])==r['n'] for r in q),'packed smoke test')
        ck(integrity.read('packed/conversion.json')['records']==integrity.read('both9/conversion.json')['records'],'packed recipe')
        ck(integrity.read('w4kv2/conversion.json')['records']==integrity.read('fit2/conversion.json')['records'],'same projection scheme')
        ck(integrity.read('fit2/conversion.json')['records']==integrity.read('fit4/conversion.json')['records'],'fit4 recipe')
    return buckets
def check_operators():
    from trace_record import check as check_layout
    ck(check_layout(R)['bytes_verified']==2096,'illustrated record')
    capture=rows('capture/manifest.jsonl')
    cal=rows('cal/manifest.jsonl')
    ck(len(capture)==len(cal)==8,'capture manifest')
    for i,(a,b)in enumerate(zip(capture,cal)):
        ck(a['i']==b['i']==i and a['sha']==b['sha']and a['n']==b['n']==(2048 if i<4 else 4096),'capture contents')
        ck(a['counts']=={'a':16,'q':16,'g':64,'d':64}and b['count']==256,'hooks')
    groups=group(rows('kv.jsonl'),lambda x:(x['tr'],x['mode']))
    sample_set={(l,j)for l in range(3,64,4)for j in range(8)}
    ck(len(groups)==31 and all({(x['layer'],x['id'])for x in ar}==sample_set for ar in groups.values()),'KV replay matrix')
    ck(all(len(x['count'])==16 and sum(x['count'])==4*256*4096 for x in rows('bins.jsonl')),'centroid observations')
    ck(all(len(x['changed'])==len(x['ratios'])==256 and all((not bad)or ratio<=1 for bad,ratio in zip(x['changed'],x['ratios']))for x in rows('margin.jsonl')),'projection margin')
    ck(all(r.get('rel',0)<.007 and max(r.get('errors',[0]))<.007 for f in ('fastverify','mixgrid')for r in rows(f+'.jsonl')),'cached decode reference')
    ck(all(r['rel']<.012 for r in rows('writecheck.jsonl')),'cache write reference')
    for f in ('micro','intmm','boundary','sweep','large','nibble','fastgrid','vendor','fastverify','rotcost','mixgrid','groupmm','paged','writecheck','biggest'):
        for r in rows(f+'.jsonl'):
            for name,a in r.items():
                key=name[:-8]if name.endswith('_samples')else 'us'if name in ('times','samples')else None
                if key is not None and key in r and a:
                    if f=='boundary' and r['m']==0:
                        ck(a==[0.]and r[key]==r['rel']==0,'empty tile')
                        continue
                    ck(all(math.isfinite(v) and v>0 for v in a)and math.isclose(st.median(a),r[key],rel_tol=1e-7),f+' median')
    for key,n in [('weight',240),('smooth',256),('aware',256),('groupfit',55)]:
        sizes=group(rows(key+'.jsonl'),lambda x:(x['i'],x['kind'] if 'kind'in x else x['name']))
        ck(len(sizes)==n and len(set(len(k)for k in sizes.values()))==1,key+' group sizes')
    scored=json.loads((R/'kv_policy.json').read_text(encoding='utf-8'))
    ranks=sorted(range(3,64,4),key=lambda i:st.mean(x['orel']for x in groups['rht','all']if x['id']<4 and x['layer']==i),reverse=True)
    ck(ranks[:4]==scored['correction']['4']['skip'],'protected layer ranking')
    for name,z in scored['correction'].items():
        for part,fit in [('fit',True),('eval',False)]:
            score=st.mean(0 if r['layer']in z['skip']else r['orel']for r in groups['rht','all'] if (r['id']<4)==fit)
            ck(math.isclose(score,z[part],rel_tol=1e-8),'protection score '+name)
    for name,z in scored['raw'].items():
        ck(sum({'k8v4':400,'k4v8':400,'k4v4':272,'k8v8':528}[mode]for mode in z['layers'].values())==z['bytes'],'payload '+name)
        for part,fit in [('fit',True),('eval',False)]:
            score=st.mean(r['orel']for i,mode in z['layers'].items() for r in groups['raw',mode] if r['layer']==int(i)and (r['id']<4)==fit)
            ck(math.isclose(score,z[part],rel_tol=1e-8),'policy score '+name)
def check_micro():
    expected={'margin':240,'weight':2160,'smooth':1536,'aware':1024,'kv':3968,'bins':384,'paged':23,'padding':10,'writecheck':400,'fastgrid':220,'fastverify':271,'mixgrid':42,'rotcost':15,'rotcheck':320,'micro':165,'sweep':255,'intmm':285,'boundary':240,'large':150,'refit4':256,'nibble':175,'groupfit':1650,'groupmm':146,'groupcheck':308,'vendor':30,'biggest':80}
    for k,n in expected.items():ck(len(rows(k+'.jsonl'))==n,k+' count')
    ck(all(r['equal'] and r['native']>0 and r['fused']>0 for r in rows('vendor.jsonl')),'native rescaling')
    ck(all(r['delta']<.012 and r['checked']==min(128,r['m'])for r in rows('groupcheck.jsonl')),'grouped branch')
    ck(all(r['same']is not False or r['params']=='intmm' for r in rows('biggest.jsonl')if 'same'in r),'integer kernel compatibility')
    ck(all(r['rel']is None or r['rel']<.0005 for r in rows('groupmm.jsonl')),'grouped integer result')
    ck(all(r['a']=='bf'or r['rel']<.012 for r in rows('nibble.jsonl')),'tile transform')
    ck(all(r['poison_equal'] for r in rows('paged.jsonl')),'guard bytes influence')
    ck(all(r['guard'] and r['output_equal'] and r['coded_equal'] for r in rows('padding.jsonl')),'padded stride')
    ck(all(r['guard'] and r['neg'] for r in rows('writecheck.jsonl')),'slot validation')
    ck(all(r['same'] is not False for r in rows('large.jsonl')),'large tile outputs')
    reload=json.loads((R/'reload.json').read_text(encoding='utf-8'))['records']
    ck(len(reload)==12 and all(x['max_diff']==0 and len(x['negative'])==4 for x in reload),'reload')
    return expected
if __name__=='__main__':
    partial='--partial' in sys.argv
    data=collect(not partial)
    sizes=check_micro()
    check_operators()
    if (ROOT/'replica').exists():
        from replay import compare
        data['operators'],data['timings']=compare(ROOT/'replica',True)
    target=ROOT/('preview' if partial else 'derived')
    target.mkdir(exist_ok=True)
    for k,v in data.items():write_csv(target,k,v)
    counts={k:len(v)for k,v in data.items()}
    (target/'checks.json').write_text(json.dumps({'strict':not partial,'tables':counts,'inputs':sizes},indent=1))
    print('Checked',counts,'and',len(sizes),'operator files')
