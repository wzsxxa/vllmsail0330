"""Confirm the frozen desktop logic on a second, smaller checkpoint."""
from scopetest import *
def crossmodel20(d,mode='AB'):
    groups=[];orders=[]
    for letter in mode:
        key='check'+letter
        x,y='a'+key,'b'+key
        assert tag(x)['checkpoint']==tag(y)['checkpoint']!=tag('ascope'+letter)['checkpoint']
        assert '--mm'in tag(x)['argv']and '--mm'in tag(y)['argv']and 'cworker.Fused'in tag(y)['cmd'] and 'cworker.Fused'not in tag(x)['cmd']
        assert all('--mdl'in tag(t)['argv'] and 'MIDDLE'in tag(t)['argv'] for t in (x,y))
        assert tag(x)['cards']==[2+int(letter=='B')]and tag(y)['cards']==[3-int(letter=='B')]
        assert jo(RAW/y/'pair_0.json')['align']==128
        u=getpairs(key,'_raw','_joint')
        order=fjs(key)
        orders.append([(t[0].split('_')[-1],t[1])for t in order])
        assert len(order)==182 and len(u)==91
        v=sorted(flat(u),key=lambda z:z['start'])
        assert [[x[k]for k in ('run','id','port','cap','width')]for x in v]==[q[:5]for q in order]
        for i,m in enumerate(['raw','joint']):
            source=key+'_'+m;cases=visits(source)
            assert fields(cases,'inhash')==fields(visits('scopeA_'+m),'inhash')
            assert len(set(fields(cases,'port')))==1 and max(fields(steps(cases),'oh'))<=384
            check=rows('desktop',source+'.rules')
            assert len(check)==91
            assert all(q['receipt']==r['receipt'] and q['score']==r['score']for q,r in zip(cases,check,strict=True))
        groups.append(u)
    if len(orders)==2:assert orders[0]==orders[1][::-1]
    z=flat(groups)
    c=[(letter,group)for letter,group in zip(mode,groups)]+[('合计',z)]+eachapp(z)
    src='visits/check{A,B}_{raw,joint} · desktop/*.rules.jsonl · app/checkdesign.py · app/scopeedit.py · env/checksmall.sh'
    def entry(n,v):
        t=gaprow(v,3)[:3]if keep(v)else ['—']*3
        return [n,*partition(v)[:4],*t]
    d.add('transfermodel20','更换模型后同一批任务的通过次数与共同交付用时','12 10 10 10 10 11 11 11','范围|尝试对|原通过|新通过|共同数|原全程|新全程|全程增幅',[entry(*h)for h in c],src)
    for k,g in c:
        print(k,partition(g),gaprow(g,3)if keep(g)else'-',times(g)if keep(g)else'-')
    print('check ci',tabci(z,3))
    print('applications',[(n,len(set(x['id'] for x,y in keep(g)))) for n,g in c])
    print('full',[[countfull(s,3),sumf(s,'rounds'),sumf(s,'nops')]for s in zip(*z)])
    print('moved',[(a['id'][:8],a['score'],b['score'],b['status'])for a,b in z if a['score']!=b['score']])
def shared20(d):
    """Keep only documents for which all eight observations exist and are successful."""
    panels=[]
    for exp in ('scope','check'):
        trials=[getpairs(exp+letter,'_raw','_joint')for letter in 'AB']
        assert all(len(x)==91 for x in trials)
        panels.append(trials)
    assert len({tuple(sorted((a['id'],a['inhash'])for a,b in t))for t in flat(panels)})==1
    shared=constant(flat(panels))
    shared_ids={a['id'] for a,b in shared}
    assert shared_ids and len(shared_ids)*4==len(shared)
    caption='visits/scope{A,B}_{raw,joint} · visits/check{A,B}_{raw,joint} · trial20.py / samples'
    rowsa=[];cib=[];time_rows=[]
    for name,tests in zip(('主模型','较小模型'),panels):
        pair=flat(tests)
        co=constant(tests)
        stable=[(a,b)for a,b in pair if a['id']in shared_ids]
        lbl=len(co)//2
        assert len(stable)==len(shared_ids)*2 and len(keep(stable))==len(stable)
        stats=gaprow(stable,3)
        for label,arm in zip(('逐次执行','按对象确认'),zip(*stable)):
            time_rows.append([name,label,sumf(arm,'rounds'),sumf(arm,'nops'),*[fmt(sumf(arm,field)) for field in ('init_s','model_s','total_s','judge_sec')]])
        rowsa.append([name,lbl,len(shared_ids),*stats[:3],*gaprow(pair,3)[-3:]])
        cib.append([name,*tabci(pair,3)])
        print('stable',name,lbl,partition(stable),gaprow(stable,3),tabci(stable,3),times(stable))
        print('among',name,[(k,len(z)//2,gaprow(z,3)[2])for k,z in eachapp(stable)if z])
    d.add('subset20','两套模型、两轮均通过的相同文件与全部尝试的单位时间交付量',
          '12 8 8 10 10 11 10 10 12','模型|各自|共同|原全程|新全程|同题增幅|原产出|新产出|产出增幅',rowsa,caption)
    d.add('sametime20','同一批文件上的推理请求数、动作数和各阶段用时',
          '12 14 8 8 10 10 10 10','模型|方式|请求|动作|准备|模型耗时|执行|评分',time_rows,caption)
    d.add('sensitivity20','按任务编号重复抽样时两套模型各自的时间和通过率变化',
          '13 8 12 12 10 10 11 11','模型|题数|配对下限|配对上限|得分下限|得分上限|产出下限|产出上限',cib,caption)
