"""Verify the original-service desktop experiments from redacted logs using only the standard library."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, math, sys
from functools import lru_cache

N=Path(__file__).resolve().parents[1]
BASE=N.parent
DATA=N/'raw'
OLD=BASE/'raw'
PANELS=('field','second','resume','renew','verify','guard')
RETRY=('resume','renew','verify','guard')
SMALL=('second','renew')
OLDPANELS=('cross','flex','scope')
VIEWS={'guard':('raw','safe'),'verify':('raw','focus'),'cross':('raw','ui'),'flex':('raw','ui'),'scope':('raw','ui'),
       'field':('raw','joint'),'second':('raw','joint'),'resume':('raw','focus'),'renew':('raw','focus')}
def load(p):return json.loads(p.read_bytes())
def rows(p):return list(map(json.loads,p.read_bytes().splitlines()))
def sha(b):return hashlib.sha256(b).hexdigest()
def hashof(p):return sha(p.read_bytes())
def eq(a,b):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-6)
def full(a):return a['init_s']+a['total_s']+a['judge_sec']
def index(seq):
    a={r['id']:r for r in seq}
    assert len(a)==len(seq)
    return a
@lru_cache(None)
def cases():
    items=index([z for name in ('selection','transfer')for z in load(OLD/'desktop'/(name+'.json'))['cases']])
    assert Counter(v['domain'] for v in items.values())=={'libreoffice_calc':38,'libreoffice_writer':18,'libreoffice_impress':35}
    return items
def root(name):
    return DATA if name.startswith(PANELS) else OLD

def verify_steps(a,details=False):
    steps=a['steps'];name=a['run']
    assert 1<=a['rounds']==len(steps)<=12
    assert a['nops']==sum(len(r['ops'])for r in steps)
    assert a['htoks']==sum(x['ih']for x in steps)and a['otoks']==sum(x['oh']for x in steps)
    assert a['status']in ('unsupported','budget','saved','repeated','time_limit')
    assert all(a[k]>0 and math.isfinite(a[k])for k in ('init_s','total_s','judge_sec','model_s'))
    for k,r in [('model_s','model_s'),('img_s','prep_s'),('exec_s','execute_s')]:
        assert eq(a[k],sum(z[r] for z in steps)),(name,k)
    assert sum(a[k]for k in ('model_s','img_s','exec_s'))<a['total_s']+1e-4
    assert a['nops']+sum(s['malformed'] for s in steps)<=12
    assert a.get('used_one_by_one',False)==any(s.get('one_by_one',False) for s in steps)
    if not details:return
    remaining=12
    for j,r in enumerate(steps):
        assert r['i']==j and 0<r['oh']<=384 and r['ih']>0
        step=len(r['ops'])+int(r['malformed'])
        limit=min(a['cap'],remaining)
        if name.startswith(RETRY)and not name.endswith('_raw'):
            changed=r['restored'];manual=r['one_by_one']
            assert r['observed_width']==(1440 if manual else a['width'])
            if changed:
                assert name.endswith(('_joint','_focus','_safe'))and manual and j>0
                previous=steps[j-1]
                assert previous['one_by_one']and previous['ops']and all(not op['err']and op['tool']!='stop'for op in previous['ops'])
            if manual and not changed:limit=1
            assert r['permitted']==limit
            assert not j or not steps[j-1]['one_by_one'] or manual
        elif r.get('one_by_one'):limit=1
        assert step<=limit
        remaining-=step
        if not name.endswith('_raw'):
            for op in r['ops'][:-1]:assert not op['err']and op['tool']not in ('show','stop','save')
    assert remaining>=0
def inspect(name,records=None):
    base=root(name);catalog=cases()
    if records is None:records=rows(base/'visits'/(name+'.jsonl'))
    scores=rows(base/'desktop'/(name+'.score.jsonl'));scores0=index(scores);data=index(records)
    assert scores0.keys()==data.keys()
    if name.startswith(PANELS+OLDPANELS):assert catalog.keys()==data.keys()
    for key,v in data.items():
        s=scores0[key]
        assert v['run']==s['test']==name and v['domain']==s['domain']==catalog[key]['domain']
        assert v['inhash']==catalog[key]['sha256']and v['outhash']==s['sha256']
        assert v['judge_sec']==s['judge_sec'] and v['score']==s['score']in (0,1)
        if name.startswith(PANELS+OLDPANELS):
            assert v['file_score']==s['file_score'] in (0,1)
            assert v['score']==(0 if v['status']=='unsupported'else s['file_score'])
        verify_steps(v,name.startswith(PANELS))
    return data
@lru_cache(None)
def records(name):return inspect(name)
def details(records):
    return sorted(([v['run'],v['id'],v['port'],v['cap'],v['width'],v['start']]for v in records),key=lambda q:q[-1])

def check_old(tag):
    phase=tag[:-1]
    plans=load(OLD/'desktop'/(tag+'.json'))
    names=['raw','ui'] if phase in OLDPANELS else ['plain','scoped','check'] if phase=='watch' else ['ref','opt']
    service='a'+tag if phase in OLDPANELS else 'toolsafe' if phase=='watch' else 'visionA'
    meta=load(OLD/service/'runner.json')
    assert '--speculative-config'not in meta['cmd']and '--worker-cls'not in meta['cmd']and meta['rc']==0
    include={tag+'_'+name for name in names}
    a=details([v for name in include for v in records(name).values()])
    assert len(a)==len(include)*(91 if phase in OLDPANELS else 35 if phase=='transfer'else 56)
    assert {v[2]for v in a}=={meta['port']}
    assert [v[:5]for v in a]==[v[:5]for v in plans if v[0]in include]
    return len(a)
def verify_readback(tag):
    base=DATA/'desktop'
    r=load(base/(tag+'.check.json'))
    assert r['evaluators']==load(OLD/'desktop'/'second_read.json')['evaluators']
    assert {z['name'] for z in r['measurements']}=={a[0]for a in load(base/(tag+'.json'))}
    for z in r['measurements']:
        name=z['name'];scorefile=base/(name+'.score.jsonl')
        assert z['original_scores']==hashof(scorefile)
        items=rows(scorefile);v=records(name)
        roll=[[x['id'],x['sha256'],x['file_score'],x['score'],v[x['id']]['status']=='unsupported',x['components']]for x in items]
        # The scorer may use 0.0 for an explicit refusal; the independent checker uses the integer 0.
        for row in roll:
            if row[4]:row[3]=0
        assert sha(json.dumps(roll,sort_keys=True,separators=(',',':')).encode())==z['results'],name
        assert z['n']==91 and z['files_passed']==sum(x[2]for x in roll)and z['passed']==sum(x[3]for x in roll)
        assert z['early_stops']==sum(x[4]for x in roll)and not z['initial_not_scored']
        assert z['file_only']==[x[0]for x in roll if x[2]!=x[3]]
    assert all(sum(z[k]for z in r['measurements'])==val for k,val in r['totals'].items())
    return r['totals']

def runcheck(tag):
    root0=DATA/'desktop';k=tag[:-1];runner='one'+tag
    plan=load(root0/(tag+'.plan.json'));panel=load(root0/(tag+'.json'));m=load(DATA/runner/'runner.json')
    obs=load(root0/(tag+'.observed.json'))
    log=(DATA/runner/'service.log').read_text()
    assert k in PANELS and 'speculative_config=None' in log and 'Model loading took' in log
    assert m['tag']==runner==obs['service']and m['port']==plan['port']and m['rc']==0
    assert obs['tag']==tag==plan['tag'] and obs['plan']==plan['file']==hashof(root0/(tag+'.json'))
    assert plan['created']<=m['ts']<obs['begin']<obs['ended']<=m['end_ts']
    assert m['checkpoint']==load(OLD/('acheckA' if k in SMALL else 'visionA')/'runner.json')['checkpoint']
    cmd=m['cmd']
    assert len(m['cards'])==1 and '--speculative-config'not in cmd and '--worker-cls'not in cmd
    assert cmd[2]==('$MIDDLE'if k in SMALL else '$HYBRID')
    for key,val in [('dtype','bfloat16'),('port',str(m['port'])),('mm-processor-cache-gb','0'),('tensor-parallel-size','1'),('max-model-len','24576'),('max-num-seqs','4'),('max-num-batched-tokens','8192')]:
        assert cmd[cmd.index('--'+key)+1]==val,key
    assert sorted(z['width']for z in obs['sizes'])==([640,1440]if k in ('verify','guard')else[640,960,1440])
    for name,dig in plan['panels'].items():assert hashof(OLD/'desktop'/(name+'.json'))==dig
    for name,dig in plan['code'].items():
        f=N/'app'/name
        if not f.is_file()or name=='audit.py'and k not in RETRY:f=BASE/'app'/name
        assert hashof(f)==dig,name
    sys.path.insert(0,str(N/'app'))
    import plan20,revisit20,confirm20,guardplan20
    arms,seed=(guardplan20.LIMITED,guardplan20.SEED4)if k=='guard'else(confirm20.FINAL,confirm20.SEED3)if k=='verify'else(revisit20.RETRY,revisit20.SEED2)if k in RETRY else(plan20.ARMS,plan20.SEED)
    assert plan['arms']==[list(y)for y in arms]and plan['seed']==seed
    assert panel==plan20.plan(OLD/'desktop',tag,m['port'],arms,seed)
    allv=[]
    for arm,cap,width,rule in arms:
        name=tag+'_'+arm;v=records(name)
        rules=index(rows(root0/(name+'.rules.jsonl')))
        assert rules.keys()==v.keys()
        for uid,x in v.items():
            q=rules[uid]
            assert q['run']==name and q['score']==x['score']and q['receipt']==x['receipt']
            assert (q['reason']!='none')==x.get('used_one_by_one',False)
            assert q['reason']in ('none','initial','page')
            if arm=='raw':assert not q['matched'] and not q['conflicts']and q['reason']=='none'
        allv.extend(v.values())
    order=details(allv)
    assert [a[:5] for a in order]==[a[:5]for a in panel]
    assert obs['begin']<=order[0][-1]<order[-1][-1]<=obs['ended']
    assert len({int(sha((x['id']+'_'+x['run']).encode())[:12],16)%900000000 for x in allv})==len(panel)
    def delta(n):return obs['after'][n]-obs['before'][n]
    for counter,key in [('request_prompt_tokens_count','rounds'),('request_generation_tokens_count','rounds'),('prompt_tokens_total','htoks'),('generation_tokens_total','otoks')]:
        assert delta(counter)==sum(v[key]for v in allv),(tag,counter,delta(counter),sum(v[key]for v in allv))
    assert delta('mm_cache_hits_total')==0
    extra=load(root0/(tag+'save.json'))
    assert len(extra)==len(arms)*4
    for h in extra:
        v=records(h['run'])[h['id']]
        assert h['hash']==v['outhash']and h['score']==v['score']and h['rounds']==v['rounds']
    return dict(port=m['port'],device=m['cards'][0],plan=plan['file'],cases=len(panel),requests=int(delta('request_prompt_tokens_count')),
        input_tokens=int(delta('prompt_tokens_total')),output_tokens=int(delta('generation_tokens_total')),scored=verify_readback(tag))

def pairs(kind,left=None,right=None,rounds='AB'):
    if left is None:left,right=VIEWS[kind]
    out=[]
    for rep in rounds:
        a,b=[records(kind+rep+'_'+x)for x in (left,right)]
        assert a.keys()==b.keys()
        for uid in sorted(a):
            x,y=a[uid],b[uid]
            assert x['inhash']==y['inhash'] and x['port']==y['port']
            out.append((x,y))
    return out

def summary(items):
    a,b=zip(*items)
    common=[(x,y)for x,y in items if x['score'] and y['score']]
    n=len(common);p,q=zip(*common)
    left,right=[sum(x['score']for x in s)for s in (a,b)]
    result=dict(attempts=len(a),before=left,after=right,both=n,before_only=left-n,after_only=right-n,neither=len(items)-left-right+n)
    for key,fn in [('execute',lambda v:v['total_s']),('inclusive',full)]:
        u,v,all0,all1=[sum(map(fn,t))for t in (p,q,a,b)]
        result[key]=dict(common_before=u,common_after=v,paired_gain=u/v-1,all_before=all0,all_after=all1,
                   all_success_rate_gain=right*all0/left/all1-1,at_least_double=sum(fn(x)>=2*fn(y) for x,y in common))
    active=[(x,y)for x,y in common if x['status']==y['status']=='saved']
    result['active_pairs']=len(active)
    if active:result['active_gain']=sum(full(x)for x,y in active)/sum(full(y)for x,y in active)-1
    result['all_file_passes']=[sum(r['file_score'] if r.get('file_score')is not None else r['score'] for r in g)for g in (a,b)]
    result['common_calls']=[sum(x['rounds']for x in g)for g in (p,q)]
    result['common_restored_calls']=[sum(step.get('restored',False)for x in g for step in x['steps'])for g in (p,q)]
    if len(a)==182:
        stable={x['id']for x,y in common if sum(w['id']==x['id']for w,z in common)==2}
        result['stable_tasks']=len(stable)
        fixed=[(x,y)for x,y in common if x['id']in stable]
        if fixed:result['stable_gain']=sum(full(x)for x,y in fixed)/sum(full(y)for x,y in fixed)-1
    return result

def frames():
    sys.path.insert(0,str(BASE/'tools'))
    from frame20 import SIZES,SEED,INSTRUCTION,design
    import statistics as st
    source=records('secondA_raw')
    groups={}
    for kind,model in [('frame','visionA'),('frameSmall','acheckA')]:
        per=[];prior=None
        for letter in 'AB':
            tag=kind+letter
            d=DATA/tag;ref=DATA/'desktop'/(tag+'.plan.json')
            cfg=load(ref);res=load(d/'verified.json');runner=load(d/'runner.json')
            assert hashof(ref)==res['plan']and hashof(d/'frames.jsonl')==res['samples']
            assert runner['checkpoint']==load(OLD/model/'runner.json')['checkpoint']
            assert runner['rc']==0 and runner['tag']==tag and len(runner['cards'])==1
            assert 'speculative_config=None'in (d/'service.log').read_text()
            assert cfg['created']<=runner['ts']<res['ended']<=runner['end_ts']
            assert cfg['code']==hashof(BASE/'tools/frame20.py')and cfg['source']=='secondA_raw'
            assert cfg['question_sha']==sha(INSTRUCTION.encode())and cfg['seed']==SEED and cfg['outputs']==16
            assert [w['width']for w in res['warm']]==list(SIZES)
            seq=rows(d/'frames.jsonl');steps=[[x['id'],x['width']]for x in seq]
            assert len(seq)==273 and steps==design(source,letter)==cfg['steps']
            if prior is not None:assert steps==prior[::-1]
            prior=steps
            for j,row in enumerate(seq):
                assert row['frame']==source[row['id']]['steps'][0]['image_sha']
                assert row['outputs']==16 and row['inputs']>0 and row['total_ms']>=row['first_ms']>0
                assert row['height']*8==row['width']*5
                assert row['salt_sha']==sha((tag+'-'+str(j)).encode())
            def delta(k):return res['after'][k]-res['before'][k]
            assert delta('mm_cache_hits_total')==0 and delta('prefix_cache_hits_total')==0
            assert delta('request_generation_tokens_count')==len(seq)
            assert delta('generation_tokens_total')==len(seq)*16
            assert delta('prompt_tokens_total')==sum(x['inputs']for x in seq)
            per.extend(seq)
        groups[kind]={}
        for size in SIZES:
            s=[r for r in per if r['width']==size]
            assert len(s)==182 and all(n==2 for n in Counter(r['id']for r in s).values())
            assert len({(z['id'],z['image_sha'],z['inputs'])for z in s})==91
            groups[kind][str(size)]=dict(n=len(s),unique_frames=len({r['frame']for r in s}),
                **{name:st.median(r[name]for r in s)for name in ('inputs','nbytes','prep_ms','first_ms','total_ms')})
    return groups

def guardcheck(tag):
    d=DATA/'desktop';p=d/(tag+'.effects.jsonl')
    v=rows(p);lookup={(z['run'],z['id']):z for z in v}
    assert len(lookup)==len(v)
    measured=0;restores=0
    for name in sorted({r[0]for r in load(d/(tag+'.json'))}):
        rules=index(rows(d/(name+'.rules.jsonl')))
        for uid,a in records(name).items():
            key=name,uid
            if a.get('used_one_by_one')or rules[uid]['conflicts']:assert key in lookup
            if key not in lookup:continue
            item=lookup.pop(key)
            assert item['receipt']==a['receipt'] and len(item['effects'])==len(a['steps'])
            allowed=False;blocked=0;spent=False
            for row,ops in zip(a['steps'],item['effects']):
                assert [(y['tool'],y['err'])for y in row['ops']]==[(v['op'],v['error'])for v in ops]
                blocked+=sum(x['blocked']for x in ops)
                if 'restored' in row:
                    assert row['restored']==allowed
                    restores+=int(allowed)
                    if allowed:spent=True
                    allowed=(name.endswith(('_joint','_focus','_safe'))and row['one_by_one']and bool(ops)
                             and all(not v['blocked']and not v['error']and v['op']!='stop'for v in ops))
                    if name.endswith('_safe'):
                        from effects20 import ALLOWED
                        allowed=allowed and not spent and len(ops)==1 and ops[0]['op']in ALLOWED
                for v in ops:
                    if 'targets'in v:assert v['op']=='color'and v['targets']>=1
            assert blocked==rules[uid]['conflicts']
            measured+=1
    assert not lookup
    return dict(guard_or_color_events=measured,reopened_calls=restores)

def summary20():
    if not __debug__:raise RuntimeError('请关闭 -O 再核对')
    old={k+r:check_old(k+r)for k in ('proof','transfer','watch',*OLDPANELS)for r in ('ABC'if k=='proof'else 'AB')}
    new={k+r:runcheck(k+r)for k in PANELS for r in 'AB'}
    for name in new:new[name].update(guardcheck(name))
    for k in PANELS:
        assert new[k+'A']['device']!=new[k+'B']['device']
        def ids(tag):
            return [(r[0].split('_')[1],r[1])for r in load(DATA/'desktop'/(tag+'.json'))]
        assert ids(k+'A')==list(reversed(ids(k+'B')))
    for case in load(DATA/'desktop/cases20.json'):
        v=records(case['run'])[case['id']]
        assert case['hash']==v['outhash']and case['score']==v['score']and case['rounds']==v['rounds']
    view={k:summary(pairs(k))for k in VIEWS}
    view.update(proof=summary(pairs('proof','ref','opt','ABC')),transfer=summary(pairs('transfer','ref','opt')),watch=summary(pairs('watch','plain','check')))
    tests={k+'_'+a+'_'+b:summary(pairs(k,a,b)) for k in PANELS if k not in ('guard','verify') for a,b in [('raw','ui'),('ui','joint')]+([('joint','focus'),('raw','joint')]if k in RETRY else [])}
    tests.update(guard_raw_focus=summary(pairs('guard','raw','focus')),guard_focus_safe=summary(pairs('guard','focus','safe')))
    return dict(fixed_output=frames(),legacy_same_service=old,panels=new,desktop=view,contrasts=tests,
        total=sum(d['cases'] for d in new.values()),requests=sum(d['requests']for d in new.values()))
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--json',action='store_true')
    args=arg.parse_args()
    data=summary20()
    if args.json:print(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    else:
        print('新增尝试',data['total'],'服务调用',data['requests'])
        for key,r in data['desktop'].items():
            print(key,'通过',r['before'],'→',r['after'],'共同',r['both'],'全程 %.2f%%'%(100*r['inclusive']['paired_gain']))
