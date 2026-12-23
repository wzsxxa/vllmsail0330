"""Independent offline re-count, Python 3.11+ standard library only. Does not call a service."""
import json,statistics as st,hashlib,collections,itertools,sys,os,argparse,math
from decimal import Decimal
from pathlib import Path
root=Path(__file__).resolve().parents[1]
R=root/'raw'
def get(name):return json.loads((R/name).read_bytes())
def rows(name):return list(map(json.loads,(R/(name+'.jsonl')).read_bytes().splitlines()))
def digest(v):return hashlib.sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest()
def runner(tag):return get(tag+'/runner.json')
def match(x,y):
    a,b=runner(x),runner(y)
    assert a['cards']==b['cards'] and a['checkpoint']==b['checkpoint'] and a['ready']>0 and b['ready']>0
    for key in '--dtype --tensor-parallel-size --pipeline-parallel-size --max-num-seqs --max-model-len --max-num-batched-tokens'.split():
        assert a['cmd'][a['cmd'].index(key)+1]==b['cmd'][b['cmd'].index(key)+1]
    return len(a['cards'])
def timepairs(t1,t2,s):
    cards=match(t1,t2)
    groups=collections.defaultdict(list)
    a,b=[rows(f'{t}/{s}')for t in (t1,t2)]
    for u,v in zip(a,b,strict=True):
        assert [u[k]for k in ('s','b','n','rep','kind','seed')]==[v[k]for k in ('s','b','n','rep','kind','seed')]
        if u['rep']<0:continue
        rate=[]
        for r in u,v:
            assert r['delta'].get('prefix_cache_hits_total',0)==0
            assert r['b']==len(r['rows'])
            for sample in r['rows']:
                assert sample['s']==r['s'] and sample['n']==r['n']==len(sample['ids'])
                assert sample['a']==digest(sample['ids'])
                assert len(sample['t'])==sample['events'] and sum(t[0]for t in sample['t'])==sample['n']
            speed=r['b']*r['n']/r['sec'];assert math.isclose(speed,r['tps'])
            rate.append(speed)
        assert [p['q']for p in u['rows']]==[p['q']for p in v['rows']]
        groups[(u['b'],u['s'],u['n'])].append([*rate,u['rep']])
    data=[]
    for key,v in groups.items():
        x,y,rep=zip(*v)
        assert list(rep)==list(range(8 if s=='hold'else 5))
        ma=st.median(x);mb=st.median(y)
        data.append(dict(cards=cards,load=key,before=ma,after=mb,gain=mb/ma-1,hits=sum(b/a>=1.2 for a,b,j in v),n=len(v),lowest=min(b/a-1 for a,b,j in v)))
    assert len(data)==(2 if s=="test" else 6)
    return data
def timing():
    result={}
    for cards,main,rep,buf in [
        (1,'s_ref s_join2','sr2b sj2b','front6 frontj6')]:
        for name in ('original','buffer'):
            panels=[]
            for i,k in enumerate(('regular','rep_b','rep_c')):
                ref,opt=(buf if name=='buffer'else rep if i else main).split()
                v=timepairs(ref,opt,k);assert all(x['cards']==cards for x in v)
                panels+=v
            result[f'{cards}_{name}']=dict(groups_passed=sum(q['gain']>=.2 for q in panels),batches_passed=sum(q['hits']for q in panels),n=sum(q['n']for q in panels),minimum_gain=min(q['gain']for q in panels),values=panels)
    return result
def quality(pairs):
    result={}
    for a,b in pairs:
        match(a,b)
        for ds,n in [('ceval',1346),('gsm',1319)]:
            x,y=[sorted(rows(t+'/'+ds),key=lambda r:r['i'])for t in (a,b)]
            assert len(x)==len(y)==n
            for i,(q,r)in enumerate(zip(x,y),1):
                assert i==q['i']==r['i'] and q['q']==r['q']and q['gold']==r['gold']
                for u in q,r:
                    norm=Decimal if ds=='gsm'else str
                    assert (u['pred']is not None and norm(u['pred'])==norm(u['gold']))==u['hit']
            result[' '.join([a,b,ds])]=dict(n=n,before=sum(u['hit']for u in x),after=sum(u['hit']for u in y),lost=sum(u['hit']and not v['hit']for u,v in zip(x,y)),recovered=sum(not u['hit']and v['hit']for u,v in zip(x,y)))
    return result
def memory():
    files=get('inventory/dense235.json')
    want={v['file']:v for v in files['shards']}
    done=rows('inventory/verify235')
    assert len(done)==len(set(x['file']for x in done))==len(want)==118
    for x in done:
        info=want[x['file']]
        assert x['complete'] and x['sha256']==info['remote_digest'] and x['header_hash']==info['header_hash']
        assert x['bytes']==info['pos']+info['head'] and x['tensors']==info['n']
    assert sum(x['tensors']for x in done)==files['tensors']
    assert sum(x['bytes']-x['head']for x in done)==files['bytes']
    a=timepairs('mainTP','mainEP','regular')
    return dict(shards=len(want),tensors=files['tensors'],bytes=files['bytes'],speed=a)
def capacity():
    names='load6orig','load6lean'
    assert match(*names)==6
    trials=[rows(t+'/pressure')for t in names]
    out={}
    assert len(trials[0])==len(trials[1])==10
    assert all(runner(k)['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15' for k in names)
    for width in (12,13,16):
        s=[]
        for fam in trials:
            units=[x for x in fam if x['b']==width and x['rep']>=0]
            assert [x['rep']for x in units]==[0,1,2]
            for r in units:
                assert r['delta']['request_success_total']==len(r['rows'])==width
                for v in r['rows']:
                    assert v['s']==7808 and len(v['ids'])==v['n']==384
                    assert digest(v['ids'])==v['a']
                assert math.isclose(r['tps'],width*384/r['sec'],rel_tol=1e-9)
            s.append(dict(seconds=st.median(r['sec']for r in units),
                     last_first_s=st.median(max(v['ttft']for v in r['rows'])for r in units)/1000,
                     preemptions=sum(r['delta']['num_preemptions_total']for r in units),
                     peak=max(g['num_requests_running']for r in units for at,g in r['gauges']if 'num_requests_running'in g),
                     signature=digest([(r['salt'],[v['q']for v in r['rows']])for r in units])))
        assert s[0]['signature']==s[1]['signature']
        out[width]=dict(zip(names,s))
    return out
def reproducibility():
    """Match the serialized and parallel replays by original input digest, independently of submit order."""
    names=['seq6orig','seq6lean']
    assert match(*names)==match('load6orig',names[0])==6
    allrows={}
    original,=[r for r in rows('load6orig/pressure')if r['rep']==0 and r['b']==16]
    keys=[u['q']for u in original['rows']]
    assert len(set(keys))==16
    salts=None
    for t in names:
        batches=rows(t+'/order235')
        assert [b['mode']for b in batches]==['forward1','forward2']+['single']*16+['reverse','forward3']
        assert [b['idx']for b in batches]==list(range(20))
        assert len(set(b['salt']for b in batches))==20
        if salts is None:salts=[b['salt']for b in batches]
        assert salts==[b['salt']for b in batches]
        assert runner(t)['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
        assert ('moepipe.Lean'in runner(t)['cmd'])==(t==names[1])
        for pos,b in enumerate(batches):
            assert b['delta']['request_success_total']==len(b['rows'])==b['b']
            assert b['delta'].get('prefix_cache_hits_total',0)==0
            assert b['n']==384 and b['s']==7808
            key=b['mode']
            indices=list(range(16))
            if key=='single':indices=[pos-2]
            if key=='reverse':indices=indices[::-1]
            assert [u['index']for u in b['rows']]==indices
            byq=allrows.setdefault((t,key),{})
            for u in b['rows']:
                assert u['q']==keys[u['index']] and u['q']not in byq
                assert len(u['ids'])==u['n']==384 and digest(u['ids'])==u['a'] and u['s']==7808
                byq[u['q']]=u['ids']
    assert len(allrows)==10 and all(set(v)==set(keys) for v in allrows.values())
    def assess(a,b):
        sizes=[next((i for i in range(384) if allrows[a][k][i]!=allrows[b][k][i]),384)for k in keys]
        counts={str(threshold):sum(v>=threshold for v in sizes)for threshold in (1,32,128,384)}
        return dict(first=' / '.join(a),second=' / '.join(b),at_least=counts,median=st.median(sizes),prefix=sizes)
    tests=[assess((t,'forward1'),(t,kind))for t in names for kind in ('forward2','reverse','forward3','single')]
    return tests+[assess((names[0],kind),(names[1],kind))for kind in ('forward1','forward2','single','reverse','forward3')]

def measured_readings():
    """Recreate the synthetic logs with no worker imports and score literal digits independently."""
    import random,re
    modes=('adjacent','spaced','shuffled')
    basis=get('inventory/readingcards.json')
    assert len(basis)==16
    for i,b in enumerate(basis):
        rnd=random.Random(810235+i);first=rnd.randrange(1000,9453)
        nums=rnd.sample(range(100000,1000000),416)
        assert b['readings']==[[first+j,rnd.choice('东南西北'),v]for j,v in enumerate(nums)]
        dispersed=[13*j+rnd.randrange(13)for j in range(32)]
        shuffled=dispersed[:];rnd.shuffle(shuffled)
        assert b['targets']==dict(zip(modes,[list(range(i*24+5,i*24+37)),dispersed,shuffled]))
    services=('meter6orig','meter6lean')
    assert match(*services)==6
    out={};seen=collections.defaultdict(set);all_answers=[]
    for tag in services:
        assert runner(tag)['cards']==list(range(4,10))
        assert runner(tag)['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
        assert ('moepipe.Lean'in runner(tag)['cmd'])==(tag==services[-1])
        v=rows(tag+'/meter')
        assert len(v)==len(set(r['salt'] for r in v))==6
        ans={};tally={g:collections.Counter() for g in modes}
        for i,r in enumerate(v):
            assert r['batch']==i and r['rep']==i//3 and r['salt']==digest(['reading-lookup',i])
            assert r['delta']['request_success_total']==16 and r['delta'].get('prefix_cache_hits_total',0)==0
            assert [x['sheet'] for x in r['rows']]==list(range(16))[::(1 if i<3 else -1)]
            for x in r['rows']:
                n=x['sheet'];k=x['kind'];part=(r['rep'],n,k)
                assert k==modes[(n+min(i,5-i))%3]and part not in ans
                assert x['s']==7808 and len(x['ids'])==x['n']<=384 and x['a']==digest(x['ids'])
                assert x['n']==sum(int(e[0])for e in x['events'])>0
                assert x['positions']==basis[n]['targets'][k]
                seen[n,k].add((x['q'],x['text_sha']))
                truth=[basis[n]['readings'][j][::2]for j in x['positions']]
                assert truth==x['gold'] and len(truth)==len(set(fields[0] for fields in truth))==32
                points=[list(map(int,a.groups()))for a in re.finditer(r'(?<!\d)([0-9]{4})\s*[:：]\s*([0-9]{6})(?!\d)',x['answer'])]
                assert points==x['counts']['items']
                ordered=sum(x==y for x,y in zip(points,truth))
                keys=sum(x[0]==y[0]for x,y in zip(points,truth))
                correct=sum([got for key,got in points if key==uid]==[v]for uid,v in truth)
                exact=int(x['answer'].strip()=='\n'.join('%d:%d'%(a,b)for a,b in truth))
                score={'exact':exact,'ordered':int(ordered==32==len(points)),'order_hits':ordered,'id_hits':keys,
                    'restored_hits':correct,'reorder':int(correct==32==len(points))}
                assert all(x['counts'][key]==v for key,v in score.items())
                tally[k].update(dict(score,requests=1,targets=32,tokens=x['n']))
                ans[part]=x
        assert all(c['requests']==32 and c['targets']==1024 for c in tally.values())
        out[tag]=dict(by_request=tally,preemptions=sum(z['delta'].get('num_preemptions_total',0)for z in v))
        all_answers.append(ans)
    assert len(seen)==48 and all(len(values)==1 for values in seen.values())
    assert len({list(values)[0][0] for values in seen.values()})==48
    a,b=all_answers
    assert len(a)==len(b)==96 and a.keys()==b.keys()
    out['equal']={k:sum(a[q]['ids']==b[q]['ids']for q in a if q[2]==k)for k in modes}
    out['same_readings']={t:sum(sorted(v[i,j,'shuffled']['gold'])==v[i,j,'spaced']['gold'] for i in [0,1]for j in range(16))for t,v in zip(services,all_answers)}
    assert set(out['same_readings'].values())=={32}
    out['reordered']={t:reorder_counts(v)for t,v in zip(services,all_answers,strict=True)}
    return out

def reorder_counts(v):
    """Use a multimap per reply. Align the two proposed orders by sheet, pass, then singleton key."""
    cells=collections.Counter()
    turns=collections.Counter()
    for i in (0,1):
        for j in range(16):
            user,ordered=[v[i,j,g]for g in ('shuffled','spaced')]
            assert user['gold']!=ordered['gold'] and sorted(user['gold'])==ordered['gold']
            statuses=[]
            for sample in [user,ordered]:
                lookup=collections.defaultdict(list)
                for k,y in sample['counts']['items']:lookup[k].append(y)
                flags=[int(lookup[k]==[ref])for k,ref in user['gold']]
                valid=int(all(flags)and len(sample['counts']['items'])==32)
                assert valid==sample['counts']['reorder']and sum(flags)==sample['counts']['restored_hits']
                statuses.append((flags,valid))
            for a,b in zip(statuses[0][0],statuses[1][0],strict=True):
                cells[str(a)+str(b)]+=1
            turns[str(statuses[0][1])+str(statuses[1][1])]+=1
    assert sum(cells.values())==1024 and sum(turns.values())==32
    return dict(items=dict(cells),requests=dict(turns))


def recount_formats():
    """Read the saved decimal strings again without the model/tokenizer, and verify the constraint and order."""
    import re
    svc='guard6lean';ref='meter6lean'
    assert match(svc,ref)==6 and runner(svc)['cards']==list(range(4,10))
    assert runner(svc)['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert 'moepipe.Lean'in runner(svc)['cmd']
    regex=r'[0-9]{4}:[0-9]{6}(\n[0-9]{4}:[0-9]{6}){31}'
    basis=get('inventory/readingcards.json')
    code=get('inventory/readtoken.json')
    assert code['outputs']==384 and code['checkpoint']=='main235'
    assert all(code['entries'][str(i+15)]==str(i)for i in range(10))
    panels={}
    for t in ('meter6orig','meter6lean'):
        panels[t]={(b['batch'],x['sheet']):x for b in rows(t+'/meter')for x in b['rows']}
        assert len(panels[t])==96
    trials=rows(svc+'/format')
    assert len(trials)==len({c['salt']for c in trials})==12
    panels['free']={};panels['constrained']={}
    for j,trial in enumerate(trials):
        batch,turn=divmod(j,2);active=bool((batch+turn)%2)
        assert (trial['batch'],trial['rep'],trial['turn'],trial['flag'])==(batch,batch//3,turn,active)
        assert trial['pattern']==(regex if active else None)
        assert trial['salt']==digest(['reading-format',batch,turn])
        assert trial['delta'].get('prefix_cache_hits_total',0)==0 and trial['delta']['request_success_total']==16
        assert [v['sheet'] for v in trial['rows']]==list(range(16))[::(1 if batch<3 else -1)]
        result=panels['constrained'if active else'free']
        for x in trial['rows']:
            key=batch,x['sheet'];base=panels[ref][key]
            assert key not in result and all(x[k]==base[k] for k in ('positions','gold','s','sheet','kind','q','text_sha'))
            assert len(x['ids'])==x['n']==sum(ev[0]for ev in x['events'])and x['n']<=384 and digest(x['ids'])==x['a']
            assert x['finish']in ('length','stop')
            result[key]=x
    def compute(items):
        collected=collections.Counter()
        for x in items:
            rebuilt=''.join(code['entries'][str(i)] for i in x['ids'])
            assert rebuilt==x['answer']
            text=rebuilt.strip()
            strict=re.findall(r'(?<!\d)([0-9]{4})\s*[:：]\s*([0-9]{6})(?!\d)',text)
            limit=[[int(k),int(v)]for k,v in strict]
            assert x['counts']['items']==limit and x['counts']['ordered']==int(limit==x['gold'])
            assert x['counts']['order_hits']==sum(u==v for u,v in zip(limit,x['gold']))
            assert x['counts']['id_hits']==sum(u[0]==v[0]for u,v in zip(limit,x['gold']))
            assert x['counts']['exact']==int(text=='\n'.join('%d:%d'%(a,b)for a,b in x['gold']))
            broad=re.findall(r'([0-9]+)\s*[:：]\s*([0-9]+)',text)
            allnums={r[2]for r in basis[x['sheet']]['readings']}
            restored=0
            for uid,expected in x['gold']:
                values=[v for k,v in broad if k==str(uid)]
                strict_vals=[int(v)for k,v in strict if k==str(uid)]
                restored+=int(strict_vals==[expected])
                if not values:name='absent'
                elif len(values)>1:name='duplicate'
                elif len(values[0])<6:name='short'
                elif int(values[0])!=expected:
                    name='wrong'
                    collected['zero_first']+=int(len(values[0])==6 and values[0].startswith('0'))
                    collected['elsewhere']+=int(int(values[0])in allnums)
                elif values[0]!=str(expected):name='leading_zero'
                else:name='correct'
                collected[name]+=1
            assert restored==x['counts']['restored_hits']and int(restored==len(strict)==32)==x['counts']['reorder']
            collected['count']+=1
            collected['shape']+=int(re.fullmatch(regex,text)is not None)
            for k in ['ordered','order_hits','restored_hits','id_hits','exact']:collected[k]+=x['counts'][k]
        assert len(items)*32==sum(collected[k]for k in ['absent','duplicate','short','wrong','leading_zero','correct'])
        return dict(collected)
    out={}
    for t,g in panels.items():
        assert len(g)==96
        out[t]={kind:compute([x for x in g.values()if kind=='all'or x['kind']==kind])for kind in ('adjacent','spaced','shuffled','all')}
    out['paired']=dict(collections.Counter(str(v['counts']['ordered'])+str(panels['constrained'][k]['counts']['ordered'])for k,v in panels['free'].items()))
    assert code['tokens']==sum(x['n']for v in panels.values()for x in v.values())
    assert set(code['entries'])=={str(i)for v in panels.values()for x in v.values()for i in x['ids']}
    out['decoded']={k:code[k]for k in ('outputs','tokens','tokenizer_sha256')}
    out['batch_times']=[dict(batch=z['batch'],turn=z['turn'],limited=z['flag'],seconds=z['sec'])for z in trials]
    return out

def visit(tag,source):
    q={u['id']:u for u in rows('desktop/'+tag+'.score')}
    cases=rows('visits/'+tag)
    assert len(q)==len(cases)==len(set(u['id']for u in cases))
    for u in cases:
        s=q[u['id']]
        assert u['run']==tag==s['test']and u['inhash']==source[u['id']]['sha256'] and u['outhash']==s['sha256']
        assert u['score']==s['score']in(0,1)
        assert u['rounds']==len(u['steps']) and u['nops']==sum(len(x['ops'])for x in u['steps'])
        assert u['htoks']==sum(x['ih']for x in u['steps']) and u['otoks']==sum(x['oh']for x in u['steps'])
        if tag.startswith(('cross','flex','scope','check')):
            assert u['score']==(0 if u['status']=='unsupported'else u['file_score'])
            assert max(x['oh']for x in u['steps'])<=384 and u['nops']+sum(x['malformed']for x in u['steps'])<=12
    return {u['id']:u for u in cases}
def summarize(v):
    a,b=zip(*v);same=[p for p in v if all(q['score'] for q in p)]
    sa=sum(u['score']for u in a);sb=sum(u['score']for u in b)
    out=dict(attempts=len(a),before=sa,after=sb,both=len(same),before_only=sa-len(same),after_only=sb-len(same))
    for key,cols in (('execute',['total_s']),('inclusive',['total_s','init_s','judge_sec'])):
        def total(rows):return sum(sum(r[c]for c in cols)for r in rows)
        first,second=[total(arm)for arm in zip(*same)]
        out[key]=dict(common_before=first,common_after=second,paired_gain=first/second-1,all_before=total(a),all_after=total(b),all_success_rate_gain=sb*total(a)/sa/total(b)-1)
    return out
def archived_desktop(tags):
    src={c['id']:c for item in ('selection','transfer')for c in get('desktop/'+item+'.json')['cases']}
    assert len(src)==91
    result={}
    for prefix in tags:
        left,right={'proof':('ref','opt'),'watch':('plain','check')}.get(prefix,('raw','joint'))
        pairs=[]
        for letter in ('ABC'if prefix=='proof'else'AB'):
            base=prefix+letter
            x,y=[visit(base+'_'+t,src)for t in (left,right)]
            assert set(x)==set(y) and len(x)==(56 if prefix in ('proof','watch')else 91)
            if left=='raw':
                u={} if prefix=='check' else visit(base+'_ui',src)
                if prefix!='check':assert set(u)==set(x)
                order=get('desktop/'+base+'.json')
                fourth=[]
                if prefix=='scope':
                    prev=visit(base+'_limit',src)
                    assert set(prev)==set(x)
                    fourth=list(prev.values())
                if prefix in ('scope','check'):
                    for arm in (('raw','ui','limit','joint')if prefix=='scope'else ('raw','joint')):
                        ident=base+'_'+arm
                        proof={r['id']:r for r in rows('desktop/'+ident+'.rules')}
                        a=rows('visits/'+ident)
                        assert len(proof)==len(a) and all(proof[r['id']]['receipt']==r['receipt']and proof[r['id']]['score']==r['score']for r in a)
                observed=sorted([*x.values(),*u.values(),*y.values(),*fourth],key=lambda v:v['start'])
                assert [[w[q]for q in ('run','id','port','cap','width')]for w in observed]==[c[:5]for c in order]
                assert runner('a'+base)['cards']==runner('b'+prefix+('B'if letter=='A'else'A'))['cards']
                if letter=='A':original=[(c[0].split('_')[1],c[1])for c in order]
                else:assert original==[(c[0].split('_')[1],c[1])for c in order[::-1]]
            pairs.extend((x[i],y[i])for i in sorted(x))
        result[prefix]=summarize(pairs)
    return result
def scoring_views():
    q=get('desktop/zoom_check.json')
    assert len(q)==8 and len({r['id']for r in q})==1
    cases={r['run']:r for r in q}
    results={}
    for prefix in ('scope','check'):
        pairs=[]
        for letter in 'AB':
            combo=[]
            for kind in ('raw','joint'):
                name=prefix+letter+'_'+kind
                reg={v['id']:v for v in rows('visits/'+name)}
                z=cases[name]
                r=reg[z['id']]
                assert all(r[k]==z[k] for k in ('run','inhash','outhash','status','score','file_score','receipt'))
                assert z['initial']==260 and z['final']<260 and z['file_score']==1
                assert [(v,e)for v,n,e in z['actions']]==[(op['tool'],op['err']) for m in r['steps'] for op in m['ops']]
                assert z['final']==[n for v,n,e in z['actions']if v=='zoom'and not e][-1]
                for u in reg.values():
                    if u['status']=='saved':
                        op=u['steps'][-1]['ops'][-1]
                        assert op['tool']=='save'and not op['err']
                combo.append(reg)
            a,b=combo
            assert a.keys()==b.keys() and len(a)==91
            pairs.extend((a[k],b[k])for k in a)
        results[prefix]={}
        for option in ('file','task','explicit'):
            def only(u):
                score=int(u['file_score'])
                if option=='task':score=int(u['score'])
                if option=='explicit':score*=int(u['status']=='saved')
                return dict(u,score=score)
            results[prefix][option]=summarize([(only(v),only(w))for v,w in pairs])
    return results

def horizon():
    data={}
    for n in (1,2,4,8):
        for k in (2,3):
            v=[]
            for b in range(3):
                t=f'h{n}b{b}m'
                v.extend(timepairs(t+'0',t+str(k),'hold'))
            data[f'{n}_{k}']=dict(groups_passed=sum(x['gain']>=.2 for x in v),batches_passed=sum(x['hits']for x in v),n=sum(x['n']for x in v),minimum_gain=min(x['gain']for x in v),values=v)
    return data
def manifests():
    result={}
    for p in sorted(R.rglob('*.sha256')):
        n=0
        for line in p.read_text().splitlines():
            if not line.strip():continue
            left,right=line.strip().split(maxsplit=1)
            if len(left)==64:src=root/right;sha=left
            else:
                src=root/'app'/(left+'.json');sha=right
                assert src.read_bytes()==(R/'desktop'/src.name).read_bytes()
            assert hashlib.sha256(src.read_bytes()).hexdigest()==sha,(p.name,src)
            n+=1
        assert n
        result[p.name]=n
    return result
def pages():
    d={}
    for label,base,test,second in [('ordinary','pool6','poolaudit_ref','seqbig'),('compact','poolk6','poolaudit_opt','seqcompact')]:
        z={}
        A=rows(base+'/pool');B=rows(test+'/pool')
        assert len(A)==len(B)==30
        correct=collections.Counter()
        for a,b in zip(A,B):
            assert a['delta']==b['delta']
            for x,y in zip(a['rows'],b['rows'],strict=True):
                assert all(x[q]==y[q]for q in ('q','s','n','req','tenant'))
                if x['a']==y['a']:correct[a['b']]+=1
        for t,r in [(base,A),(test,B)]:
            events=rows(t+'/events')
            assert sum(x['b']for x in r)==sum(e.get('status')=='FINISHED_LENGTH_CAPPED'for e in events)==63
            assert events[0]['free']==events[-1]['free']==40
            z[t]=dict(requests=63,seconds=sum(x['sec']for x in r),hits=sum(x['delta']['prefix_cache_hits_total']for x in r),preemptions=sum(e['kind']=='preempt'for e in events))
            assert z[t]['preemptions']==sum(x['delta']['num_preemptions_total']for x in r)
        z['same_by_parallelism']=dict(correct)
        if (R/second/'replay.jsonl').exists():
            data=rows(second+'/replay')
            if len(data)==24:
                out=collections.defaultdict(dict)
                for batch in data:
                    r,i,u=batch['rep'],batch['index'],batch['shape']
                    orig=B[10*r+i]
                    assert batch['delta']['prefix_cache_hits_total']==0
                    for j,(x,y)in enumerate(zip(batch['rows'],orig['rows'],strict=True)):
                        assert x['q']==y['q'] and digest(x['ids'])==x['a'] and len(x['ids'])==y['n']
                        out[r,i,j][u]=x['a']
                assert len(out)==33 and all(len(x)==4 for x in out.values())
                z['identical']=dict((a+' '+b,sum(x[a]==x[b]for x in out.values()))for a,b in [('one','oneR'),('group','groupR'),('one','group'),('oneR','groupR')])
        d[label]=z
    return d
def fixed_commands():
    doc=get('desktop/command_replay.json')
    assert [(x['ix'],x['arm']) for x in doc]==[(i,j)for i in range(6)for j in range(2)]
    import importlib.util as util
    src=util.spec_from_file_location('commands',root/'app/command_set.py')
    command=util.module_from_spec(src);src.loader.exec_module(command)
    result=[]
    for i,(k,source,groups)in enumerate(command.cases()):
        old,new=doc[2*i:2*i+2]
        assert all(old[f]==new[f]for f in ('id','inhash','trace_receipt','commands','origin'))
        q,=[v for v in rows('visits/'+source)if v['id'].startswith(k)]
        assert old['id']==q['id'] and old['trace_receipt']==q['receipt']and old['inhash']==q['inhash']and old['origin']==source
        assert groups==old['commands'] and [[op[0]for op in batch]for batch in groups]==[[o['tool']for o in v['ops']]for v in q['steps']]
        for run in (old,new):
            assert run['saved']==(run['statuses'][-1]=='saved')
            if not run['saved']:assert run['inhash']==run['outhash']
            if 'spacing'in run:assert run['file_score']==int(run['spacing']==[1,2,1.5])
        result.append([i,k,source,old['file_score'],new['file_score']])
    return result
def fill_order():
    detail=get('desktop/fill_check.json')
    series=['scope'+l+'_'+a for l in 'AB'for a in ('raw','ui','limit','joint')]
    assert [v['run']for v in detail]==series
    result={}
    for q in detail:
        name=q['run']
        r,=[v for v in rows('visits/'+name)if v['id']==q['id']]
        diff,=[v for v in rows('desktop/'+name+'.score')if v['id']==q['id']]
        assert q['receipt']==r['receipt'] and q['out']==diff['sha256']
        assert q['file_score']==r['score']==diff['score']
        assert q['sequence']==[op['tool']for batch in r['steps']for op in batch['ops']]
        assert q['area']=='C2:C29'and q['errors']==0
        assert q['formula_count']==q['nonempty'] and 0<=q['formula_count']<=28
        result[name]=dict(sequence=q['sequence'],written=q['formula_count'],score=q['file_score'])
    return result

def edit_parameters():
    out=get('desktop/transfer_arguments.json')
    records={}
    assert len(out)==16
    for q in out:
        key=q['run']
        r,=[v for v in rows('visits/'+key) if v['id']==q['id']]
        assert all(q[k]==r[k] for k in ('id','inhash','outhash','receipt','rounds','score'))
        assert [(i,n,e)for i,n,a,e in q['actions']]==[(i,o['tool'],o['err'])for i,s in enumerate(r['steps'],1)for o in s['ops']]
        assert (key,q['id'][:8])not in records
        records[key,q['id'][:8]]=q
    assert len({v['id']for v in out})==2
    assert len({v['inhash']for v in out})==2
    assert len({v['run']for v in out})==8
    lost=[]
    for task in ('51b11269','57667013'):
        r,t=[records['checkA_'+k,task]for k in ('raw','joint')]
        assert r['score']==1 and t['score']==0
        lost.append(task)
    assert t['source_style']['color_digest']==t['saved_style']['color_digest']
    assert t['saved_style']['yellow_face']==r['saved_style']['yellow_rgb']==4
    return dict(records=len(records),lost=lost)
def review_files():
    again=get('desktop/second_read.json')
    assert len(again['evaluators'])==4
    records=again['measurements']
    assert sorted(v['name']for v in records)==sorted(p.name.removesuffix('.score.jsonl')for p in (R/'desktop').glob('*.score.jsonl'))
    good=[];total_count=0
    for m in records:
        sx=m['name']
        p=R/'desktop'/(sx+'.score.jsonl')
        assert m['original_scores']==hashlib.sha256(p.read_bytes()).hexdigest()
        q=rows('desktop/'+sx+'.score')
        assert m['n']==len(q) and m['passed']==sum(z['score']for z in q)
        assert m['files_passed']-m['passed']==len(m['file_only'])
        if sx in ('unopened','untouched'):
            assert not m['files_passed']
            continue
        t=rows('visits/'+sx)
        assert len(t)==len(q)
        assert m['early_stops']==sum(z['status']=='unsupported' for z in t)
        for uid in m['file_only']:
            z,=[u for u in t if u['id']==uid]
            assert not z['score']and z['status']=='unsupported'
            good.append([sx,uid,z['nops']])
        total_count+=len(t)
    for f,v in again['totals'].items():assert sum(m[f]for m in records)==v
    assert len(records)==63 and again['totals']['n']==total_count+91
    assert {x[1][:8]for x in good if x[0]in ('equal_one','structA_full')}=={'ecc2413d','abed40dc'}
    return dict(sessions=len(records),all=again['totals'],initial=91,attempts=total_count,file_only=good)

def transfer_timing():
    ids=sorted(range(1,1320),key=lambda i:digest(('transfer-v1',i)))[:99]
    result={}
    for n,h in itertools.product((1,2),('l','s')):
        prefix=f'x{n}{h}'
        left,right=[prefix+suffix for suffix in 'rv']
        names=[runner(left),runner(right)]
        assert match(left,right)==n
        assert 'cworker.Fused'in names[1]['cmd'] and 'cworker.Fused'not in names[0]['cmd']
        assert ('MIDDLE'in names[0]['argv'])==(h=='s')
        assert (names[1]['ts']<names[0]['ts'])==((n==1)==(h=='s'))
        tickets=timepairs(left,right,'newticket')
        text=[rows(label+'/mathprefix')for label in (left,right)]
        control={q['i']:q for q in rows((left if h=='s'else's_ref')+'/gsm')}
        for run in text:
            assert [i for z in run for i in z['qids']]==ids
            assert len(run)==22
        batches=collections.defaultdict(list)
        for u,v in zip(*text,strict=True):
            assert u['ds']==v['ds'] and u['b']==v['b'] and u['rep']==v['rep'] and u['qids']==v['qids']
            for z in (u,v):
                assert z['n']==64 and z['b']==len(z['rows'])==len(z['qids'])==z['delta']['request_success_total']
                assert math.isclose(z['n']*z['b']/z['sec'],z['tps'])
                assert z['delta'].get('prefix_cache_hits_total',0)==0
                for i,r in zip(z['qids'],z['rows'],strict=True):
                    assert (r['q'],r['s'])==(control[i]['q'],control[i]['s'])
                    assert r['n']==64==len(r['ids']) and digest(r['ids'])==r['a']
            if u['rep']>=0:
                batches[u['b']].append([u['tps'],v['tps'],u['rep'],
                     any(z['eos'] in q['ids']for z in (u,v)for q in z['rows'])])
        runs=[]
        for b,g in sorted(batches.items()):
            a,c,j,ended=zip(*g)
            assert list(j)==list(range(10))
            u,v=st.median(a),st.median(c)
            other=[it for it in g if not it[-1]]
            def rate(k):return st.median(z[k]for z in other)
            runs.append(dict(concurrency=b,original=u,changed=v,gain=v/u-1,eos_batches=sum(ended),without_early=rate(1)/rate(0)-1))
        result[prefix]=dict(tickets=tickets,gsm=runs)
    return result

def prompt_check(include_new=True):
    """Decode the measured token IDs with a small byte map, compare to the deterministic prompts and original hashes."""
    import gzip
    packed=json.loads(gzip.decompress((R/'inventory/readingprompts.json.gz').read_bytes()))
    codebook={int(k):bytes.fromhex(v)for k,v in packed['byte_pieces'].items()}
    assert packed['tokenizer_sha256']==get('inventory/readtoken.json')['tokenizer_sha256']
    assert packed['header']==[151644,872,198]
    assert packed['tail']==[151645,198,151644,77091,198,151667,271,151668,271]
    assert len(packed['by_digest'])==96
    validated={}
    docs=[get('inventory/readingcards.json')]
    if include_new:docs.append(get('bound6lean/newcards.json'))
    for q,(sid,i,kind,ids)in packed['by_digest'].items():
        tokens=packed['header']+ids+packed['tail']
        assert len(tokens)==7808 and digest(tokens)==q
        if sid>=len(docs):continue
        decoded=b''.join(codebook[t]for t in ids).decode('utf-8')
        entry=docs[sid][i]
        lines=entry['readings'];positions=entry['targets'][kind]
        assert len(lines)==416 and len(positions)==32
        selected=[lines[n][0]for n in positions]
        serial=decoded.split('\n')[0][2:]
        rng=hashlib.sha256(('batch'+str(i)).encode()).hexdigest()
        seq=''.join(str(int(v,16)%10)for v in rng)
        assert len(serial)>=1 and serial==(seq*(1+len(serial)//64))[:len(serial)]
        header='以下是网络巡检记录，单号和上行量均为整数。按末尾给出的单号顺序逐行摘录对应的上行量。只输出32行，每行格式为四位单号、英文冒号、六位上行量，不要单位、空格、标题或代码框。'
        ending='请按以下顺序摘录，注意保持次序。只输出单号和对应的上行量。'
        expected=['批号'+serial,header]+[f'单{key} {area}区 上行{amount}KB'for key,area,amount in lines]+[ending,' '.join(map(str,selected))]
        assert decoded=='\n'.join(expected)
        validated[q]=(sid,i,kind,digest(decoded))
    assert len(validated)==48*len(docs)
    groups=['meter6orig/meter','meter6lean/meter','guard6lean/format']
    if include_new:groups.append('bound6lean/range')
    compared=collections.Counter()
    for tag in groups:
        for batch in rows(tag):
            for entry in batch['rows']:
                observed=validated[entry['q']]
                assert observed==(batch.get('sample',0),entry['sheet'],entry['kind'],entry['text_sha'])
                compared[tag]+=1
    assert sum(compared.values())==(576 if include_new else 384)
    return dict(templates=len(validated),tokens_per_request=7808,checks=compared)

def field_comparison():
    """Independently reconstruct the holdout sheets. Compare rows from the two regexes by input hash."""
    import random,re
    label='bound6lean'
    assert match(label,'guard6lean')==6 and runner(label)['cards']==list(range(4,10))
    assert 'moepipe.Lean'in runner(label)['cmd'] and runner(label)['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    modes=['adjacent','spaced','shuffled']
    sources=[get('inventory/readingcards.json'),get(label+'/newcards.json')]
    assert len(sources[0])==len(sources[1])==16
    for n,f in enumerate(sources[1]):
        g=random.Random(n+960235)
        first=g.randrange(1000,9453)
        values=g.sample(range(100000,1000000),416)
        assert f['readings']==[[first+i,g.choice('东南西北'),w]for i,w in enumerate(values)]
        spaced=[i*13+g.randrange(13)for i in range(32)]
        shuffled=spaced.copy();g.shuffle(shuffled)
        assert f['targets']==dict(zip(modes,[list(range(24*n+5,24*n+37)),spaced,shuffled]))
    widths=r'[0-9]{4}:[0-9]{6}(\n[0-9]{4}:[0-9]{6}){31}'
    interval=r'[0-9]{4}:[1-9][0-9]{5}(\n[0-9]{4}:[1-9][0-9]{5}){31}'
    vocab=get('inventory/readtoken.json')['entries']
    prior={(x['sheet'],x['kind']):x for batch in rows('meter6lean/meter')for x in batch['rows']}
    assert len(prior)==48
    series=rows(label+'/range')
    assert len(series)==12==len({x['salt']for x in series})
    bag=[{},{}]
    totals=[collections.defaultdict(collections.Counter)for j in (0,1)]
    for r,b in enumerate(series):
        seq,turn=divmod(r,2)
        mode=(seq+turn)%2;sample=seq//3
        assert (b['batch'],b['turn'],b['sample'],int(b['constrained']))==(seq,turn,sample,mode)
        assert b['salt']==digest(['range-reading',seq,turn])
        assert b['pattern']==(interval if mode else widths)
        assert b['delta']['request_success_total']==16 and b['delta'].get('prefix_cache_hits_total',0)==0
        assert len(b['rows'])==16 and b['sec']>=max(x['done']for x in b['rows'])
        summary=totals[mode][sample,'all']
        summary['seconds']+=b['sec']
        summary['preemptions']+=int(b['delta'].get('num_preemptions_total',0))
        for t,x in enumerate(b['rows']):
            order=modes[(seq+t)%3];key=(sample,t,order)
            assert x['kind']==order and x['sheet']==t and key not in bag[mode]
            assert x['s']==7808 and len(x['ids'])==x['n']==sum(e[0]for e in x['events'])<=384
            assert x['a']==digest(x['ids']) and x['answer']==''.join(vocab[str(v)] for v in x['ids'])
            card=sources[sample][t]
            assert x['positions']==card['targets'][order]
            if sample==0:assert all(x[k]==prior[t,order][k] for k in ('q','text_sha','positions','gold'))
            gold=[card['readings'][j][::2]for j in x['positions']]
            assert len(gold)==32 and gold==x['gold'] and all(100000<=v<1000000 for _,v in gold)
            found=[[int(k),int(v)]for k,v in re.findall(r'(?<!\d)([0-9]{4})\s*[:：]\s*([0-9]{6})(?!\d)',x['answer'])]
            exact=int(gold==found)
            correct=sum(k==w for k,w in zip(gold,found))
            ids=sum(k[0]==w[0]for k,w in zip(gold,found))
            assert (x['counts']['items'],x['counts']['ordered'],x['counts']['order_hits'],x['counts']['id_hits'])==(found,exact,correct,ids)
            stats=dict(requests=1,items=32,noncompliant=sum(v<100000 for _,v in found),keys=ids,
                  correct=correct,complete=exact,format=int(bool(re.fullmatch(widths,x['answer'].strip()))),tokens=x['n'])
            summary.update(stats);totals[mode][sample,order].update(stats)
            bag[mode][key]=(x['q'],x['text_sha'],exact,correct)
    a,b=bag
    assert len(a)==len(b)==96 and a.keys()==b.keys()
    assert len({v[0]for v in a.values()})==96 and all(a[k][:2]==b[k][:2]for k in a)
    result={}
    for sample,name in enumerate(('previous','new')):
        pairs=[k for k in a if k[0]==sample]
        assert len(pairs)==48
        pair_counts=collections.Counter(str(a[k][2])+str(b[k][2])for k in pairs)
        result[name]=dict(pair_counts=pair_counts)
        for arm,t in zip(('width','range'),totals,strict=True):
            result[name][arm]={k:t[sample,k]for k in modes+['all']}
            assert all(t[sample,k]['items']==512 for k in modes)
    return result

def main():
    if not __debug__:raise RuntimeError('请关闭 -O 再运行核验')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',choices=['initial','cross','all'],default='all')
    p.add_argument('--json',action='store_true')
    a=p.parse_args()
    names=['proof'];metrics=[('s_ref','s_join2'),('t_b45','t_join45'),('q_ref','q_join8'),('ob4b','oj4b')]
    if a.panel!='initial':names+=['cross']
    saved=timing()
    output={'timing':{k:q for k,q in saved.items() if k.startswith('1_')},'designs':manifests(),'pool':pages()}
    sys.path.insert(0,str(root/'多卡独立对照'/'tools'))
    from check13 import summary13
    output['independent_13']=summary13()
    if a.panel=='all':
        output['isolated_start']={prefix:timepairs(prefix+'_ref',prefix+'_opt','test')for prefix in ('pkg','fieldtest')}
        names+=['watch','flex','scope','check']
        metrics+=[('x1sr','x1sv'),('x2sr','x2sv'),('mainTP','mainEP'),('hb1q','h1b2m3'),('hb2q','h2b2m3'),('hb4q','h4b2m3'),('hb8q','h8b2m3')]
        output.update(transfer_text=transfer_timing(),scale=memory(),capacity=capacity(),replay235=reproducibility(),readings=measured_readings(),formats=recount_formats(),field_check=field_comparison(),verified_inputs=prompt_check())
    archived=set(x[0] for x in metrics if x[0] in ('t_b45','q_ref','ob4b','hb2q','hb4q','hb8q'))
    output['quality']=quality([(x,y)for x,y in metrics if x not in archived])
    sys.path.insert(0,str(root/'桌面独立对照'/'tools'))
    from audit20 import summary20
    output['independent_20']=summary20()
    keep=set(names)-{'check'}
    if a.panel=='all':keep.update(['field','second','resume','renew','verify','guard','transfer'])
    output['desktop']={k:v for k,v in output['independent_20']['desktop'].items()if k in keep}
    if a.json:print(json.dumps(output,ensure_ascii=False,indent=1,allow_nan=False))
    else:
        for k,d in output['timing'].items():print(k,'分组',d['groups_passed'],'/ 18','单批',d['batches_passed'],'/',d['n'],'最低分组 %.2f%%'%(100*d['minimum_gain']))
        for k,d in output['independent_13']['families'].items():
            print(k,'输出',d['tokens'],'原版 %.2f 改动后 %.2f 增幅 %.2f%%'%(d['a'],d['b'],100*d['gain']))
        for k,d in output['quality'].items():print(k,d['before'],'→',d['after'],'/',d['n'])
        for k,d in output['desktop'].items():
            print(k,'通过',d['before'],'→',d['after'],'共同',d['both'],'执行 %.2f%%'%(100*d['execute']['paired_gain']),'含准备评分 %.2f%%'%(100*d['inclusive']['paired_gain']))
        for k,d in output['pool'].items():print(k,'重测后输出相同',sum(d['same_by_parallelism'].values()),'/ 63')
        if 'scale'in output:print('235B',output['scale']['shards'],'个分片通过检查')
if __name__=='__main__':main()
