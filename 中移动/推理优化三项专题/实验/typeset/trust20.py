"""Quality checks on saved office artifacts, guarded action execution and paired sensitivity."""
from combine20 import *
def checked_actions(d,partial=False):
    rounds='A'if partial else'AB'
    src='visits/watch{A,B}_{plain,scoped,check} · watchdesign.py · assurance.py · target_audit.py · desktop/target{A,B}.json'
    arms=[('plain','原方式'),('scoped','加选区'),('check','再校验')]
    order=[fjs('watch'+m) for m in rounds]
    if not partial:assert [x[:2] for x in order[0]]==[[x[0].replace('watchB','watchA'),x[1]]for x in order[1][::-1]]
    notes=[];rows0=[];all0=[]
    for k in rounds:
        sample=fjs('target'+k)
        assert len(sample)==12
        blocks=[]
        for identifier,name in arms:
            lab='watch'+k+'_'+identifier
            z=visits(lab)
            assert len(z)==56 and all(y['width']==960 and y['cap']==6 and y['port']==37312 for y in z)
            assert max(fields(steps(z),'oh'))<=384
            assert max(p['nops']+bad([p])for p in z)<=12
            blocks.append(z)
            ts=[x for x in sample if x['run']==lab]
            assert len(ts)==4
            for entry in ts:
                task,=[v for v in z if v['id']==entry['id']]
                assert task['outhash']==entry['hash'] and task['score']==entry['score']
            formula,=[q for q in ts if q['id'].startswith('7e429b8d')]
            spacing,=[q for q in ts if q['id'].startswith('b21acd93')]
            values=spacing['paragraph_spacing']
            assert len(values)==3
            notes.append([k,name,formula['rounds'],formula['rollback'],formula['errors'],' / '.join(f'{x:g}'for x in values),int(formula['score']),int(spacing['score'])])
            rows0.append([k,name,sumf(z,'rounds'),sumf(z,'nops'),*explain(z)[:2],sumf(z,'score'),fmt(sumf(z,'total_s'))])
        actual=sorted(flat(blocks),key=lambda x:x['start'])
        assert [[a[q]for q in ('run','id','port','cap','width')]for a in actual]==[r[:5]for r in fjs('watch'+k)]
        assert len({tuple((x['id'],x['inhash'])for x in arm)for arm in blocks})==1
        all0+=list(zip(*blocks,strict=True))
    d.add('watchex20','查找公式与三个段落在保存后实际留下的内容','7 11 9 10 9 19 9 9','轮次|设置|调用|回滚|错格|三段行距|表格分|文档分',notes,src+' · desktop/range_checks')
    d.add('watch20','增加选区反馈和结果校验后两轮任务的执行情况','7 11 11 11 10 11 10 11','轮次|设置|调用数|动作数|保存|重复中止|通过|用时',rows0,src)
    v=duo(all0);print('watch',partition(v),gaprow(v,1),partition(duo(all0,1)),partition(duo(all0,2,1)))
    print('only',[(x['id'][:8],x['score'],y['score'],z['score'])for x,y,z in all0 if len({x['score'],y['score'],z['score']})>1])
    return all0
def fallback(y):
    val=any(x.get('one_by_one',False)for x in y['steps'])
    assert val==y.get('used_one_by_one',False)
    return val
def robust(d):
    src='visits/flex{A,B}_{raw,ui,joint} · flexdesign.py · flexible.py · fullscore.py'
    groups=suite('flex')
    labels=list(zip('AB',groups))
    z=flat(groups);v=duo(z)
    assert len(z)==182
    watch=flat(suite('cross'))
    assert all((x['id'],x['inhash'])==(y['id'],y['inhash'])for x,y in zip(flat(z),flat(watch)))
    combos=[(k,duo(a))for k,a in labels]+[('合计',v)]+[(k,duo(a))for k,a in eachapp(z)]
    variants=[(k,duo(a,1))for k,a in labels]
    detail=[]
    for k,w in labels:
        for info,items in zip(names91,zip(*w)):
            part=[u for u in items if fallback(u)]
            detail.append([k,info,len(part),sumf(part,'score'),sumf(items,'rounds'),sumf(items,'score'),sum(r['status']=='unsupported'for r in items),fmt(sumf(items,'total_s'))])
    d.add('fallback91','保留原任务预算时返回逐次执行的次数和交付情况','7 12 10 11 10 11 10 11','轮次|执行方式|回退数|回退通过|总调用|总通过|不支持|总用时',detail,src)
    d.add('taken91','启用结果校验和逐次回退以后与原版按题号核对','11 9 10 10 10 11 11 11','范围|尝试对|原通过|新通过|共同通过|仅原通过|仅新通过|均未通过',[[k,*partition(a)]for k,a in combos],src)
    d.add('robust91','加入结果校验后相同成功任务在两种计时范围内的耗时','11 9 10 10 11 10 10 11','范围|共同数|原执行|新执行|执行增幅|原全程|新全程|全程增幅',
        [[k,len(keep(a)),*gaprow(a,1)[:3],*gaprow(a,3)[:3]]for k,a in combos],src)
    print('comparable',times(v),times(constant([duo(g)for g in groups])),tabci(v),tabci(v,3),[gaprow(v,i)for i in [1,3]])
    print('only',[(a['id'][:8],a['score'],b['score'],b['status'],fallback(b))for a,b in v if a['score']!=b['score']])
    print('common3',tritime(z))
    print('previous',partition([(x[2],y[2])for x,y in zip(watch,z)]))
    bottom=[('交叉对照',duo(watch)),('加入校验',v)]
    add=d.add
    add('ci91','按任务编号重复抽样时完成速度与通过率变化的范围','13 8 12 12 10 10 11 11','试验|题数|配对下限|配对上限|得分下限|得分上限|产出下限|产出上限',[[nm,*tabci(y,3)]for nm,y in bottom],src+' · cross{A,B} · trial20.py / samples(3)')
    cv=constant([duo(g)for g in groups])
    cond=[('交叉对照',duo(watch)),('仅调交互',duo(z,1)),('加入校验',v)]
    add('whole91','从打开文件到独立评分的成功交付和全部尝试','12 10 10 10 11 10 10 11','条件|配对数|原耗时|新耗时|配对增幅|原每小时|新每小时|产出增幅',
        [[nm,len(keep(a)),*gaprow(a,3)]for nm,a in cond],src+' · cross{A,B} · full evaluation')
    before_after(d,watch,z)
    paired=[(a,b)for a,b in v if fallback(b)]
    print('fallback',partition(paired),gaprow(paired,3)if keep(paired)else'-')
    plot(d,'allcost91',['逐次执行','调整交互','联合优化'],{nm:[sumf(vv,item)for vv in zip(*z)]for item,nm in [('init_s','准备'),('model_s','模型'),('img_s','图像'),('exec_s','动作'),('judge_sec','评分')]},'两轮全部尝试的分项用时（s）',src,'bar',2.6,fmtvalue=1)

def before_after(d,watch,z):
    src='visits/cross{A,B}_{raw,joint} · visits/flex{A,B}_{raw,joint} · desktop/adaptive.json'
    records=[(a[0],a[2],b[0],b[2])for a,b in zip(watch,z,strict=True)]
    ident=fullok(records)
    assert len(ident)==len(keep(duo(watch)))==56
    def row(name,part):
        u,v,r,s=zip(*part)
        return [name,len(part),sumf(v,'rounds'),sumf(s,'rounds'),*[fmt(countfull(t,3))for t in [u,v,r,s]]]
    d.add('stableapp91','沿用前一次试验的共同成功文件后复查新增调用和总时间','12 8 10 10 12 12 12 12','应用|文件数|原调用|新调用|前次逐次|前次联合|本次逐次|本次联合',
        [row(name,subset)for name,subset in eachapp(ident)+[('合计',ident)]],src)
    print('common before_after',row('合计',ident))
    fresh=[(a,b)for x,y,a,b in records if a['score']and b['score']and not x['score']*y['score']]
    print('new shared',len(fresh),gaprow(fresh,3),[(x['id'][:8],x['score'],y['score'])for x,y in fresh])
    anchor=fjs('adaptive')
    tested={(a['run'],a['id']):a for a in flat(z)}
    assert len(anchor)==24
    for m in anchor:
        v=tested[m['run'],m['id']]
        assert v['score']==m['score'] and v['outhash']==m['hash']
    for nm in ('flexA','flexB'):
        q={r['id'][:8]:r for r in anchor if r['run']==nm+'_joint'}
        assert q['7e429b8d']['rollback']==1 and q['7e429b8d']['errors']==0
        assert q['b21acd93']['paragraph_spacing']==[1.0,1.5,1.5]
