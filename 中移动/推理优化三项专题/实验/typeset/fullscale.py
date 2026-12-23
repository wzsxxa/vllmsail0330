"""Physical placement, ranks, completions and scores for the complete 235B file set."""
from first13 import *
from functools import lru_cache
deploy235=[('mainTP','TP8'),('mainEP','TP8 加 EP'),('main42','TP4 两段'),('main8e','等分八段'),('main8d','调整八段'),('main6d','调整六段'),('lean8d','精简八段'),('lean6d','精简六段')]
def confu(t):
    state=tag(t);model=tag('mainTP')
    cards=state['cards']
    assert cards==model['cards'][:len(cards)] and state['checkpoint']==model['checkpoint']
    assert ('--enable-expert-parallel'in state['cmd'])==(t=='mainEP')
    for key in ('--dtype','--max-num-seqs','--max-num-batched-tokens','--max-model-len','--gpu-memory-utilization'):
        assert state['cmd'][state['cmd'].index(key)+1]==model['cmd'][model['cmd'].index(key)+1]
    return state
def prior235(t):
    n={'main8e':8,'main8d':8,'main6d':6,'lean6d':6,'lean8d':8}.get(t)
    if not n:return []
    p=next(z for z in jo(RAW/'inventory/ppplan.json')['cases']if z['code']=='dense235')
    a=p['mappings'][str(n)]
    rule='even'if t=='main8e'else'dp'
    stages=[0,*a[rule],p['depth']]
    run=list(map(int,tag(t)['env']['VLLM_PP_LAYER_PARTITION'].split(',')))
    assert list(np.diff(stages))==run
    v=mems(t)
    assert list(ranklog(t))==[f'PP{q}'for q in range(n)]
    return [dict(which=i+1,count=j,est=gibs(k),actual=obs,gap=obs-gibs(k))for i,(j,k,obs) in enumerate(zip(run,a[rule+'_bytes'],v,strict=True))]
def whole235(t):
    s=confu(t);mem=ranklog(t);r=runner(t)
    e=rows(t,'strong')[0]
    assert e['rep']==-1 and e['s']==128 and e['n']==128 and e['b']==1
    q=pair('mainTP',t,'strong')
    assert all(x['key']==(k,128,128,'report')for x,k in zip(q,[1,8]))
    assert delta(selected(t,'strong'),'prefix_cache_hits_total')==0
    out=dict(processes=len(mem),ready=r['ready'],peak=max(mems(t)),low=min(mems(t)),late=max(row[1]for row in mem.values()),
          cache=r['size'],cold=e['rows'][0]['ttft'],steady=tt(t,0,'strong'),one=q[0]['b'],many=q[1]['b'])
    if t.startswith('lean'):
        count=len(mem)
        start=0
        for j,per in enumerate(prior235(t)):
            record=jo(RAW/t/f'moe_stage_{j}.json')
            assert record['first']==(j==0) and record['last']==(j==count-1)
            assert record['rank']==j and record['layers']==[start,start+per['count']]
            start=record['layers'][1]
            assert len(record['parameters'])==int(record['first'])+int(record['last'])
            assert len(record['skipped'])+len(record['parameters'])==2
        assert start==94
    if (RAW/t/'ceval.jsonl').is_file() and len(rows(t,'ceval'))==1346:
        out.update(correct=shift('mainTP',t,'ceval')['b'])
    return out
def large13(d,deploy=deploy235):
    src=' '.join(t for t,lab in deploy)+' · service.log · runner.json · strong · ceval · env/suite235.sh · env/pipe235.sh · env/slim235.sh · inventory/share235.json'
    evidence=[(lab,whole235(t))for t,lab in deploy]
    d.add('real235','235B 检查点各进程装载占用及服务启动时间','14 9 12 12 12 12 13','部署方式|卡数|最低占用|最高占用|最慢装载|服务就绪|KV Cache',
       [[k,v['processes'],*[fmt(v[n])for n in ('low','peak','late','ready')],v['cache']]for k,v in evidence],src)
    d.add('actual235','同一完整检查点下首先提交的请求与预热后的稳态表现','14 12 12 11 11 12','部署方式|首次 TTFT|稳定 TTFT|单路吞吐|八路吞吐|选择正确',
       [[k,*[fmt(v[n])for n in ('cold','steady','one','many')],v['correct']]for k,v in evidence],src)
    traces={lab:prior235(t)for t,lab in deploy if t in ('main8e','main8d','main6d','lean8d','lean6d')}
    if traces:
        print('layers',[(lab,[(z['count'],fmt(z['est']),z['actual'])for z in seq])for lab,seq in traces.items()])
    if '精简八段'in traces:
        plot(d,'check235',[str(x+1)for x in range(8)],{k:[row['gap']for row in traces[k]]for k in ('调整八段','精简八段')},
            '装载量超出分段估计的部分（GiB）',src+' · inventory/ppplan.json','bar',2.58,xlabel='流水段编号',fmtvalue=2)
    elif '调整八段'in traces:
        plot(d,'check235',[str(x+1)for x in range(8)],{k+'装载量':[row['actual']for row in traces[k]]for k in ('等分八段','调整八段')},
            '各段模型占用（GiB）',src+' · inventory/ppplan.json','bar',2.58,xlabel='流水段编号',fmtvalue=2)
    if any(t=='mainEP' for t,k in deploy):
        results=pair('mainTP','mainEP')
        assert delta(selected('mainEP','regular'),'prefix_cache_hits_total')==0
        d.add('eptp235','切换专家放置方式后同一组八卡的吞吐及首个 token 到达时间','14 9 12 12 12 12 12','输入 / 输出|并发|TP 吞吐|EP 吞吐|变化|TP 首响|EP 首响',
            [[condition(v),v['key'][0],fmt(v['a']),fmt(v['b']),signedpct(v['gain']),fmt(v['a_tt']),fmt(v['b_tt'])]for v in results],
            'mainTP mainEP · regular · env/suite235.sh')
        for ds in ('ceval','gsm'):
            print(ds,shift('mainTP','mainEP',ds))
