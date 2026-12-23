"""Control unnecessarily repeated observations separately from dealing with unsupported operations."""
from trust20 import *
settings=[('_raw','逐次执行'),('_ui','仅调交互'),('_limit','逐页确认'),('_joint','按对象确认')]
def focusset(mode='AB'):
    design=[fjs('scope'+m) for m in mode];data=[];checks=[];notes=[]
    if len(mode)==2:
        assert [(x[0].split('_')[1],x[1])for x in design[0]]==[(x[0].split('_')[1],x[1])for x in design[1][::-1]]
    for l,items in zip(mode,design,strict=True):
        key='scope'+l
        a='a'+key;b='b'+key
        assert tag(a)['cards']==[2+(l=='B')] and tag(b)['cards']==[3-(l=='B')]
        assert tag(a)['checkpoint']==tag(b)['checkpoint']==tag('s_ref')['checkpoint']
        assert 'cworker.Fused'in tag(b)['cmd'] and 'cworker.Fused'not in tag(a)['cmd']
        assert jo(RAW/b/'pair_0.json')['align']==128
        assert len(items)==364
        series=[];reviews=[]
        targets=fjs(key+'save')
        assert len(targets)==16
        for z,description in settings:
            t=key+z
            reg=visits(t)
            assert len(reg)==91 and max(fields(steps(reg),'oh'))<=384
            notices=rows('desktop',t+'.rules')
            assert len(notices)==91
            for r,f in zip(reg,notices,strict=True):
                assert r['id']==f['id']and r['score']==f['score'] and r['receipt']==f['receipt']
                assert r['status']not in ('focus','time_limit')
                assert r['score']==(0 if r['status']=='unsupported'else r['file_score'])
                assert r['nops']+bad([r])<=12 and r['rounds']<=12
                assert (f['reason']!='none')==fallback(r)
            byid={x['id']:x for x in reg}
            for ex in [q for q in targets if q['run']==t]:
                truth=byid[ex['id']]
                assert truth['outhash']==ex['hash']and truth['score']==ex['score']
                if 'paragraph_spacing'in ex:
                    print(l,description,'paragraphs',ex['paragraph_spacing'],truth['score'])
            notes.append([l,description,sumf(notices,'matched'),sumf(notices,'conflicts'),sum(q['reason']=='page'for q in notices),sum(q['reason']=='initial'for q in notices),sumf(reg,'score'),fmt(countfull(reg,3))])
            series.append(reg);reviews.append(notices)
        ordered=sorted(flat(series),key=lambda x:x['start'])
        assert [[x[k]for k in ('run','id','port','cap','width')]for x in ordered]==[q[:5]for q in items]
        assert len({tuple((x['id'],x['inhash'])for x in z)for z in series})==1
        assert set(fields(series[0],'port'))==set(fields(series[1],'port'))
        assert set(fields(series[2],'port'))==set(fields(series[3],'port'))
        assert not set(fields(series[0],'port'))&set(fields(series[2],'port'))
        assert fields(series[0],'inhash')==fields(visits('crossA_raw'),'inhash')
        data.append(list(zip(*series,strict=True)))
        checks.append(list(zip(*reviews,strict=True)))
    return data,checks,notes
def scope20(d,mode='AB'):
    groups,records,panels=focusset(mode)
    rolecheck(d,mode)
    isolated20(d)
    src='visits/scope{A,B}_{raw,ui,limit,joint} · desktop/*.rules.jsonl · scopeedit.py · scopedesign.py · scopelog.py'
    allr=flat(groups);conditions=flat(records);both=duo(allr,3)
    table=d.add
    table('scoperule20','两轮不同执行方式的操作检查、逐次回退与全程用时','8 14 10 10 11 11 10 12','轮次|方式|直接定位|冲突|跨页回退|首次回退|通过|全程',panels,src)
    by=[(k,duo(z,3))for k,z in zip(mode,groups)]+[('合计',both)]+[(k,duo(z,3)) for k,z in eachapp(allr)]
    table('scopeall20','按对象确认与逐次执行在相同成功任务上的逐项对照','11 9 10 10 10 11 10 11','范围|原通过|新通过|共同数|原全程|新全程|执行增幅|全程增幅',[[nm,*partition(v)[1:4],*gaprow(v,3)[:2],gaprow(v,1)[2],gaprow(v,3)[2]]for nm,v in by],src)
    def cost(z):
        a,b=zip(*z)
        return [sumf(a,'score'),sumf(b,'score'),len(keep(z)),fmt(countfull(a,3)),fmt(countfull(b,3)),*gaprow(z,3)[3:]]
    alternatives=[('仅调交互',duo(allr,1)),('逐页确认',duo(allr,2)),('按对象确认',both)]
    table('scopegain20','保留失败和中止任务后与逐次执行比较的单位时间交付量','13 9 9 9 12 12 11 11 11',
        '优化方式|原通过|新通过|共同数|原总计|新总计|原产出|新产出|增幅',[[k,*cost(z)]for k,z in alternatives],src)
    for nm,trial in by+alternatives:
        print('scope',nm,partition(trial),times(trial),gaprow(trial,3))
    print('constant samples',times(constant([duo(g,3)for g in groups])),gaprow(constant([duo(g,3)for g in groups]),3))
    print('ci',tabci(both,1),tabci(both,3))
    print('new',[(x['id'][:8],j['score'])for x,j in both if x['score']!=j['score']])
    print('control',partition(duo(allr,3,2)),gaprow(duo(allr,3,2),3))
    for kind,select in [('直接定位',lambda x:x[3]['matched']),('选区冲突',lambda x:x[3]['conflicts']),('原跨页',lambda x:x[2]['reason']=='page')]:
        part=[(v[2],v[3])for v,x in zip(allr,conditions)if select(x)]
        print(kind,len(part),partition(part)if part else[],gaprow(part,3)if keep(part)else None)
    length=fullok(allr)
    print('common4',len(length),[[fmt(countfull(z,k))for k in (1,3)]for z in zip(*length)])
    print('common3',tritime([(x,y,u)for x,y,h,u in allr]))
    print('switch',[(z[0]['id'][:8],z[2]['rounds'],z[3]['rounds'])for z in length if z[2]['rounds']!=z[3]['rounds']])
    plot(d,'scopefour20',['逐次执行','仅调交互','逐页确认','按对象确认'],
         {nm:[sumf(arm,field)for arm in zip(*length)]for nm,field in [('准备','init_s'),('执行','total_s'),('评分','judge_sec')]},
         '四种方式均成功的累计时间（s）',src,'stack',2.62)
def rolecheck(d,mode='AB'):
    source='scope{A,B}_{limit,joint} · desktop/*.rules.jsonl · visits/*.jsonl · app/scopelog.py'
    detail=[]
    # The three single-role changes are identified by the first execution's tool records.
    # The same file IDs are retained when the launch and execution order reverses.
    items={'15aece23':'移动标题','57667013':'文字设色','edb61b14':'调整字体'}
    for letter in mode:
        key='scope'+letter
        a,b=[{q['id'][:8]:q for q in visits(key+arm)}for arm in ('_limit','_joint')]
        check=[{q['id'][:8]:q for q in rows('desktop',key+arm+'.rules')}for arm in ('_limit','_joint')]
        assert len(a)==len(b)==91 and a.keys()==b.keys()
        selected=[(a[num],b[num])for num in items]
        if letter=='A':
            assert {k for k in a if a[k]['score'] and b[k]['score'] and a[k]['rounds']>b[k]['rounds'] and check[1][k]['matched']}==set(items)
        for code,desc in items.items():
            x,y=a[code],b[code]
            detail.append([letter,desc,x['rounds'],y['rounds'],fmt(x['total_s'],3),fmt(y['total_s'],3),x['score'],y['score']])
            print('role',letter,code,'direct',check[1][code]['matched'],'a',[(q['tool'],q['err'])for s in x['steps']for q in s['ops']],
                   'b',[(q['tool'],q['err'])for s in y['steps']for q in s['ops']])
        print('matched',letter,partition(selected),times(selected)if keep(selected)else'-')
        print('differences',letter,[(code,x['score'],b[code]['score'],check[1][code]['matched'])for code,x in a.items()if x['score']!=b[code]['score']])
    d.add('role20','三个跨页编辑任务的模型调用次数、执行用时与文件判分',
          '8 15 10 10 11 11 11 11','轮次|页内操作|逐页调用|对象调用|逐页用时|对象用时|逐页得分|对象得分',detail,source)
def isolated20(d):
    data=jo(RAW/'desktop/command_replay.json')
    assert [(q['ix'],q['arm'])for q in data]==[(i,j)for i in range(6)for j in (0,1)]
    detail=[]
    titles=['行距甲','行距乙','行距丙','移动标题','调整字体','文字设色']
    def effect(r):
        if 'spacing'in r:return '、'.join('%g'%v for v in r['spacing'])
        return '已保存'if r['saved']else'要求翻页'
    for a,b in zip(data[::2],data[1::2],strict=True):
        assert all(a[k]==b[k]for k in ('id','commands','origin','trace_receipt','inhash'))
        q,=[v for v in visits(a['origin']) if v['id']==a['id']]
        assert a['trace_receipt']==q['receipt'] and q['inhash']==a['inhash']
        assert [[v[0]for v in group]for group in a['commands']]==[[v['tool']for v in step['ops']]for step in q['steps']]
        detail.append([titles[a['ix']],len(a['commands']),len(flat(a['commands'])),effect(a),effect(b),int(a['file_score']),int(b['file_score'])])
    d.add('isolate20','固定模型操作后，切换执行规则对保存内容和文件得分的影响',
          '12 8 8 18 18 11 11','操作序列|回答|动作|原规则结果|新规则结果|原得分|新得分',detail,'desktop/command_replay.json · app/command_set.py · app/command_cases.py · app/command_score.py')
