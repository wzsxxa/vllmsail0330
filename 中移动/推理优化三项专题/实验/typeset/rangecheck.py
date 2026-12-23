"""Separate old and new sheets for the field range trial. Check the real answers against their source rows."""
from formatcheck import *
minimum=r'[0-9]{4}:[1-9][0-9]{5}(\n[0-9]{4}:[1-9][0-9]{5}){31}'
scope_names=('原表','新表')
arms_names=('仅限位数','限制首位')
range_service='bound6lean'
def range_runs(alltrials=True):
    cfg=confu(range_service)
    assert cfg['cards']==list(range(4,10))and cfg['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert 'moepipe.Lean'in cfg['cmd']
    old=positionruns('meter6lean')
    sources=[cards(),jo(RAW/range_service/'newcards.json')]
    for src in sources:
        assert len(src)==16
        for card in src:
            assert len(card['readings'])==416==len(set(e[2]for e in card['readings']))
            assert all(100000<=v<=999999 and 1000<=k<=9999 for k,area,v in card['readings'])
            assert sorted(card['targets']['shuffled'])==card['targets']['spaced']
            assert [j//13 for j in card['targets']['spaced']]==list(range(32))
    assert len({tuple(map(tuple,z['readings']))for group in sources for z in group})==32
    series=rows(range_service,'range')
    if alltrials:assert len(series)==12
    assert len(series)==len({x['salt']for x in series})
    packs=[{},{}]
    for i,t in enumerate(series[:len(series)//2*2]):
        j,r=divmod(i,2);selection=j//3
        active=bool((j+r)%2)
        assert (t['batch'],t['turn'],t['sample'],t['constrained'])==(j,r,selection,active)
        assert t['pattern']==(minimum if active else FULL)
        assert t['sec']>max(x['done']for x in t['rows'])>0
        assert t['delta'].get('prefix_cache_hits_total',0)==0 and t['delta']['request_success_total']==16
        assert [x['sheet']for x in t['rows']]==list(range(16))
        for x in t['rows']:
            sheet=x['sheet'];kind=list(marknames)[(sheet+j)%3]
            key=selection,sheet,kind
            assert x['kind']==kind and key not in packs[active]
            check_row(x,sources[selection][sheet])
            if selection==0:assert all(x[z]==old[key][z]for z in ('q','text_sha','positions','gold'))
            packs[active][key]=x
    a,b=packs
    assert a.keys()==b.keys() and len({v['q']for v in a.values()})==len(a)
    for k in a:assert all(a[k][q]==b[k][q]for q in ('s','gold','q','text_sha','positions'))
    return a,b
def bound_details(g):
    fields_all=flat(x['counts']['items']for x in g)
    return [sum(bool(re.fullmatch(FULL,v['answer'].strip()))for v in g),sum(e[1]<100000 for e in fields_all),
            sumf(fields(g,'counts'),'ordered'),sumf(fields(g,'counts'),'order_hits'),sumf(fields(g,'counts'),'id_hits')]
def bound_summary(arms):
    tab=[]
    current=rows(range_service,'range')[:len(arms[0])//16*2]
    for i,source in enumerate(scope_names):
        print(source)
        choices=[k for k in arms[0]if k[0]==i]
        times=[sum(v['sec']for v in current if v['sample']==i and v['constrained']==j)for j in range(2)]
        for mode,label in [*marknames.items(),('all','合计')]:
            ids=[k for k in choices if mode=='all'or k[2]==mode]
            if not ids:continue
            x,y=[bound_details([v[k]for k in ids])for v in arms]
            tab.append([source,label,x[1],y[1],x[2],y[2],x[3],y[3]])
            print(label,len(ids),x,y)
        if choices:
            print('time',times,'transitions',collections.Counter((arms[0][k]['counts']['ordered'],arms[1][k]['counts']['ordered'])for k in choices))
    return tab
def range235(d):
    a,b=range_runs()
    assert len(a)==96
    data=bound_summary((a,b))
    for s in [a,b]:
        example=s[0,2,'shuffled']
        print('case 8032',repr(example['answer'][:26]),example['counts']['order_hits'])
    d.add('range235','相同提示下两组巡检表仅限位数与同时限制首位时的结果',
          '9 13 13 13 10 10 10 10','用表|摘录顺序|A 首位零|B 首位零|A 全对|B 全对|A 对项|B 对项',
          data,'bound6lean · range.jsonl · newcards.json · src/range235.py · env/range235.sh')
def range_effect(d):
    from plots import heat
    a,b=range_runs()
    grid=[];names=[]
    for k,src in enumerate(scope_names):
        for mode,label in marknames.items():
            names.append(src+' · '+label)
            grid.append([b[k,i,mode]['counts']['order_hits']-a[k,i,mode]['counts']['order_hits'] for i in range(16)])
    items=flat(grid)
    print('diff',collections.Counter(items),sum(x>0 for x in items),sum(x<0 for x in items),sum(items))
    heat(d,'rangeeffect235',names,[str(j)for j in range(1,17)],grid,
         source='bound6lean · range.jsonl · 每份 32 项 · 新正确数减只限位数的正确数',
         dec=0,div=True,height=2.54,lo=-max(4,abs(min(items))),hi=32)
