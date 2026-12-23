"""Diagnose missing and incorrectly copied readings separately from the strict task score."""
from readresults import *
FULL=r'[0-9]{4}:[0-9]{6}(\n[0-9]{4}:[0-9]{6}){31}'
diagnoses=['完全对应','多前导零','数值有误','不足六位','单号缺失','重复单号']
@lru_cache(None)
def cards():return jo(RAW/'inventory/readingcards.json')
def classify(u,basis=None):
    response=u['answer']
    raw=re.findall(r'([0-9]+)\s*[:：]\s*([0-9]+)',response)
    matches=group(raw,lambda x:x[0])
    src={v:i for i,(k,area,v)in enumerate((cards()if basis is None else basis)[u['sheet']]['readings'],1)}
    pieces=[]
    for j,(key,ref)in enumerate(u['gold']):
        items=matches.get(str(key),[])
        digits=items[0][1] if len(items)==1 else ''
        if not items:label=4
        elif len(items)>1:label=5
        elif len(digits)<6:label=3
        elif int(digits)!=ref:label=2
        elif len(digits)>6:label=1
        else:label=0
        lookup=src.get(int(digits))if digits else None
        pieces.append(dict(num=j+1,serial=key,ref=ref,digits=digits,count=len(items),category=label,found=lookup,source=src[ref]))
    return pieces
def sampleview(v):
    cats=flat(classify(q)for q in v)
    counts=[sum(e['category']==j for e in cats)for j in range(6)]
    assert sum(counts)==32*len(v)
    other=[e for e in cats if e['category']==2]
    return dict(n=len(v),parts=counts,bad_zero=sum(len(z['digits'])==6 and z['digits'][0]=='0'for z in other),from_row=sum(e['found']is not None for e in other),values=key_summary(v),
                format=sum(bool(re.fullmatch(FULL,q['answer'].strip()))for q in v),early=sum(q['finish']=='length'for q in v))
def invalid_digits(d):
    data=[]
    for name,s in zip(['原装载','精简装载'],reading_pairs()):
        r=sampleview(list(s.values()))
        print(name,r)
        data.append([name,*r['parts']])
        for k in marknames:print(k,sampleview([v for z,v in s.items()if z[-1]==k]))
    d.add('digits235','按目标单号重新查找后各类上行量的核对结果',
          '13 13 13 12 12 12 12','方式|完全对应|多前导零|数值有误|不足六位|单号缺失|重复单号',
          data,'meter6orig meter6lean · 逐组读取 answer · inventory/readingcards.json')
def fmtcases():
    tag2='guard6lean'
    saved=confu(tag2)
    assert saved['cards']==list(range(4,10))and saved['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert 'moepipe.Lean'in saved['cmd']
    base=positionruns('meter6lean')
    trials=rows(tag2,'format')
    assert len(trials)==len(set(fields(trials,'salt')))==12
    packs=[{},{}]
    for n,trial in enumerate(trials):
        k,i=divmod(n,2)
        switch=bool((k+i)%2)
        assert trial['batch']==k and trial['turn']==i and trial['rep']==k//3 and trial['flag']==switch
        assert trial['pattern']==(FULL if switch else None)
        assert trial['delta'].get('prefix_cache_hits_total',0)==0 and trial['delta']['request_success_total']==len(trial['rows'])==16
        assert [v['sheet'] for v in trial['rows']]==list(range(16))[::(1 if k<3 else -1)]
        for v in trial['rows']:
            sheet=v['sheet']
            key=trial['rep'],sheet,v['kind']
            assert key not in packs[switch]and list(marknames)[(sheet+min(k,5-k))%3]==v['kind']
            assert all(base[key][field]==v[field] for field in ('s','q','gold','kind','text_sha','positions'))
            check_row(v,cards()[sheet])
            packs[switch][key]=v
    assert set(packs[0])==set(packs[1])==set(base)
    return packs
def guidereads(d):
    a,b=fmtcases()
    rows_out=[]
    for i,(groupname,v)in enumerate([('自由输出',a),('固定格式',b)]):
        seq=[r for r in rows('guard6lean','format')if r['flag']==i]
        print(groupname,len(v),'sec',fields(seq,'sec'),sumf(seq,'sec'),delta(seq,'num_preemptions_total'))
        bykind=[(key,[u for k,u in v.items()if k[-1]==mode])for mode,key in marknames.items()]
        bykind.append(('合计',list(v.values())))
        for label,groupdata in bykind:
            r=sampleview(groupdata)
            print(groupname,label,r)
            rows_out.append([groupname,label,r['n'],r['format'],r['values'][1],r['values'][2],r['parts'][2],r['bad_zero'],r['from_row']])
    print('matched',collections.Counter((a[k]['counts']['ordered'],b[k]['counts']['ordered'])for k in a))
    print('samples',[(k,b[k]['counts']['ordered'],[(z['serial'],z['ref'],z['digits'],z['found'])for z in classify(b[k]) if z['category']==2][:2])for k in list(a)[:8]])
    d.add('form235','只限定每行格式和行数后相同输入的逐项核对结果',
          '12 12 8 11 11 11 10 10 11','生成方式|摘录方式|请求|格式符合|整份全对|逐行正确|数值错|首位零|别行同值',rows_out,
          'guard6lean · format.jsonl · src/format235.py · env/format235.sh')
def permute_reads(z):
    """Use the provided key list only. Group model output by key, recover user order, then score."""
    cells=[];rounds=[]
    for rep in (0,1):
        for sheet in range(16):
            raw=z[rep,sheet,'shuffled'];seq=z[rep,sheet,'spaced']
            assert seq['gold']==sorted(raw['gold'])
            outcomes=[]
            for v in [raw,seq]:
                bykey=group(v['counts']['items'],lambda x:x[0])
                restored={k:l[0][1] if len(l)==1 else None for k,l in bykey.items()}
                answers=[restored.get(k)for k,w in raw['gold']]
                assert sum(x==w for x,(_,w)in zip(answers,raw['gold']))==v['counts']['restored_hits']
                good=len(v['counts']['items'])==32 and all(x==w for x,(_,w)in zip(answers,raw['gold']))
                outcomes.append((answers,int(good)))
            direct,sorted_first=outcomes
            for j,((number,want),a,b)in enumerate(zip(raw['gold'],direct[0],sorted_first[0])):
                cells.append([rep+1,sheet+1,j+1,raw['positions'][j]+1,number,want,a,b,int(a==want),int(b==want)])
            rounds.append((direct[1],sorted_first[1]))
    return cells,rounds
def sortedcheck(d):
    data=[]
    for label,z in zip(['原装载','精简装载'],reading_pairs(),strict=True):
        cells,turns=permute_reads(z)
        common=collections.Counter((x[-2],x[-1])for x in cells)
        full=collections.Counter(turns)
        detail=[label,sum(x[0]for x in turns),sum(x[1]for x in turns),full[0,1],full[1,0],sum(c[-2]for c in cells),sum(c[-1]for c in cells),common[0,1],common[1,0]]
        print('restore',detail,common,full)
        data.append(detail)
    d.add('sortrestore235','先按单号排序再恢复提问次序时整份和逐项核对的变化',
          '13 10 10 9 9 10 10 9 9','装载方式|原全对|新全对|恢复份|失去份|原对项|新对项|恢复项|失去项',data,
          'meter6orig meter6lean · meter.jsonl · spaced 和 shuffled · 按单号恢复用户次序')
