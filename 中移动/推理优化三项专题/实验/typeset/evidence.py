from sheets import *
from trial20 import (cohort,keep,visits,domain,strip,samples,errors,bad,getpairs,
                     partition,countfull,constant,explain,measures,hit)
def series(ch,early=False):
    work={1:[('s_ref','s_join2'),('sr2b','sj2b'),('front6','frontj6')],
          2:[('t_b45','t_join45'),('tb67b','tj67b'),('front67','frontj67')],
          4:[('q_ref','q_join8'),('qb8b','qj8b'),('front8r','frontj8')],
          8:[('oct4','octm4'),('ob4b','oj4b'),('frontoct','frontjoct')]}
    for v in [0,1]:
        for n in ([1]if ch==11 else [2,4,8]):
            if early and v and n in (2,8):continue
            for j,k in enumerate(['regular','rep_b','rep_c']):
                a,b=work[n][2 if v else 0 if j==0 else 1]
                yield (n,'按块复测' if v else '首次对照','ABC'[j],k,a,b)
def excel_time(book,early=False):
    grouped_rows=[];detail=[];specs=[];seen=set();soakdata=[]
    ch=book.ch
    for cards,meth,groupname,k,a,b in series(ch,early):
        z=pair(a,b,k)
        configs=tag(a),tag(b)
        assert configs[0]['cards']==configs[1]['cards']and len(configs[0]['cards'])==cards
        for i,v in enumerate(z):
            batchsize,nin,nout,kind=v['key'];first=len(detail)+5
            for j,(u,w)in enumerate(zip(batch(a,i,k),batch(b,i,k))):
                m=len(detail)+5
                assert u['delta'].get('prefix_cache_hits_total',0)==w['delta'].get('prefix_cache_hits_total',0)==0
                assert len(u['rows'])==len(w['rows'])==batchsize
                assert sumf(u['rows'],'n')==sumf(w['rows'],'n')==batchsize*nout
                assert all(r['q']==q['q']for r,q in zip(u['rows'],w['rows']))
                same=sum(r['a']==q['a']for r,q in zip(u['rows'],w['rows']))
                key=hashlib.sha256(''.join(fields(u['rows'],'q')).encode()).hexdigest()[:14]
                info=acceptance([w])
                detail.append([meth,cards,groupname,batchsize,nin,nout,j+1,
                     expr(f'D{m}*F{m}',batchsize*nout,'int'),dec(u['sec'],6),dec(w['sec'],6),
                     expr(f'H{m}/I{m}',u['tps'],'f3'),expr(f'H{m}/J{m}',w['tps'],'f3'),
                     expr(f'L{m}/K{m}-1',v['rep'][j],'p2'),same,dec(mf(u['rows'],'ttft'),2),dec(mf(w['rows'],'ttft'),2),
                     info['steps'],info['draft'],info['yes'],a,b,k,txt(key)])
            r=len(grouped_rows)+5;end=len(detail)+4
            def medianfield(c,n):return expr(f"MEDIAN('逐批计时'!{c}{first}:{c}{end})",n,'f3')
            grouped_rows.append([meth,cards,groupname,batchsize,nin,nout,medianfield('K',v['a']),medianfield('L',v['b']),
                          expr(f'H{r}/G{r}-1',v['gain'],'p2'),
                          expr(f"MIN('逐批计时'!M{first}:M{end})",min(v['rep']),'p2'),
                          expr(f"""COUNTIF('逐批计时'!M{first}:M{end},">=0.2")""",sum(x>=.2 for x in v['rep']),'int'),v['same'],v['n'],a,b])
        for tag0,type0 in zip((a,b),('原版','投影与预测')):
            if tag0 in seen:continue
            seen.add(tag0)
            t=tag(tag0);p=runner(tag0)
            def val(opt):
                cmd=t['cmd']
                return cmd[cmd.index(opt)+1]if opt in cmd else'—'
            specs.append([tag0,type0,' '.join(map(str,t['cards'])),len(t['cards']),val('--max-model-len'),
                         val('--max-num-seqs'),val('--max-num-batched-tokens'),val('--dtype'),
                         dec(p['ready'],3),p['load'],p['memory'],p['size'],t['checkpoint']['config.json'][:16]])
    prefix='11' if ch==11 else '13'
    core='ablation'+prefix+' replay'+prefix+(''if ch==11 else ' wide13 rerun13')
    if not early or ch==11:
        from dashboard import timing_view
        timing_view(book,grouped_rows,core)
    book.data('分组对照','端到端输出吞吐的分组判定',
              '每行各取原版与改动后 5 批的中位吞吐。增幅按两者的比值减 1，最低单批另按同一输入配对。左侧可筛选读流方式、卡数和组次。',
              '对照|卡数|输入组|并发|输入|输出|原 token/s|新 token/s|分组增幅|最低单批|达标批数|全文相同|请求数|原编号|新编号',
              grouped_rows,'15 9 10 9 10 10 15 15 14 14 11 11 10 15 15',
              '逐批计时 · regular、rep_b、rep_c',None,4,core,[(8,.2),(9,.2)])
    book.data('逐批计时','每批实测时间、实际输出数量与预测接收量',
              '各时间从批次提交计至响应收完。TTFT 列为本批请求中位值，单位为 ms。输入摘要前 14 位由本批有序的请求摘要重新求得，全文相同按输出序列比对。',
              '对照|卡数|输入组|并发|输入|输出|批次|总输出|原耗时（s）|新耗时（s）|原 token/s|新 token/s|批次增幅|全文相同|原 TTFT|新 TTFT|起草轮|候选数|接收数|原编号|新编号|记录文件|输入摘要',
              detail,'15 9 10 9 10 10 9 11 15 15 14 14 14 10 12 12 11 11 11 15 15 15 20',
              '各编号目录下同名 jsonl · 已去除预热','repeat'+prefix,4,'replay'+prefix,[(12,.2)])
    book.data('服务配置','计时服务的实际设备、启动参数与日志',
              '物理卡号按部署顺序排列。就绪和加载时间以秒计，装入权重的设备内存以 GiB 计。选取日志中对应的末次进程记录，不将各进程时间相加。',
              '编号|配置|卡号|卡数|长度上限|并发上限|单步预算|类型|就绪|装载|装载占用|可用 token|配置摘要',
              specs,'16 16 23 8 12 12 12 15 13 12 12 16 21','runner.json · service.log',None,2,'ablation'+prefix)
    dates=[('s_ref','s_join2','单卡')]if ch==11 else[('t_b45','t_join45','双卡'),('q_ref','q_join8','四卡'),('ob4b','oj4b','八卡')]
    if ch==13 and not early and (RAW/'mainEP/gsm.jsonl').exists():
        dates.append(('mainTP','mainEP','235B 两种切分'))
    if not early:
        from evidence_plus import extension
        extension(book)
        if 'othertext'+prefix in book.labels:
            from evidence_plus import crosschecks
            place=1 if ch==11 else 2
            crosschecks(book,place)
            dates.append((f'x{place}sr',f'x{place}sv','较小模型'))
        for n in ([1]if ch==11 else[2,4,8]):
            dates.append((f'hb{n}q',f'h{n}b2m3',{1:'单卡',2:'双卡',4:'四卡',8:'八卡'}[n]+'三步复测'))
    quality=[];summ=[]
    for a,b,nm in dates:
        for ds,name in [('ceval','C-Eval'),('gsm','GSM8K')]:
            x=shift(a,b,ds)
            l=len(quality)+5
            for u,w in zip(answers(a,ds),answers(b,ds)):
                good=int(u['hit']);new=int(w['hit'])
                quality.append([nm,name,u['i'],u['subject'],txt(u['gold']),txt(u['pred']or'—'),txt(w['pred']or'—'),good,new,
                             ('对转错' if good else'错转对')if new!=good else('均正确' if good else'均未得分'),
                             int(u['a']==w['a']),u['n'],w['n'],u['stop'],w['stop'],a,b,txt(u['q'][:14])])
            e=len(quality)+4;r=len(summ)+5
            summ.append([nm,name,x['total'],expr(f"SUM('逐题评分'!H{l}:H{e})",x['a'],'int'),expr(f"SUM('逐题评分'!I{l}:I{e})",x['b'],'int'),
                expr(f'D{r}/C{r}',x['a']/x['total'],'p2'),expr(f'E{r}/C{r}',x['b']/x['total'],'p2'),expr(f'G{r}-F{r}',x['gap'],'p3'),
                x['lost'],x['fixed'],x['same'],a,b])
    names='switch'+prefix+(''if ch==11 else' again13')
    book.data('题集汇总','按题号配对的任务得分与变化范围',
              '原、新正确数根据逐题评分表求和。答对率相减得到有符号的比例差，未识别的答案按失败保留。'+('235B 行分别对应张量并行与专家并行。'if ch==13 else''),
              '服务|题集|总数|原正确|新正确|原得分率|新得分率|得分率差|对转错|错转对|全文相同|原编号|新编号',
              summ,'21 12 10 11 11 13 13 14 10 10 12 14 14','各对应目录下 ceval 与 gsm',None,2,names)
    w=book.data('逐题评分','完整题集的提取结果和两种执行方式的逐题得分',
              '每行按题号、输入摘要和参考答案匹配。未解析出的答案记为横线。全文相同取完整生成序列摘要的比较值，1 为相同，0 为不同。',
              '服务|题集|题号|学科|参考值|原提取|新提取|原得分|新得分|判定|全文相同|原输出|新输出|原结束|新结束|原编号|新编号|输入摘要',
              quality,'20 13 9 28 18 18 18 10 10 12 12 10 10 11 11 14 14 20','各对应目录下 ceval 与 gsm',None,3,names)
    w.conditional_format(4,9,len(quality)+3,9,dict(type='text',criteria='containing',value='对转错',format=book.warning))
    for t,v in ([('soak6','soak'),('aged13','sentinel')]if ch==11 else[('tj67b','soak'),('qj8b','soak'),('oj4b','soak')]):
        for x in selected(t,v):
            u=x['rows'];r=len(soakdata)+5
            soakdata.append([t,'固定' if v=='sentinel'else '轮换',x['rep']+1,x['b'],u[0]['s'],x['n']if v=='soak'else u[0]['n'],sumf(u,'n'),dec(x['sec'],5),
                            expr(f'G{r}/H{r}',x['tps'],'f3'),dec(mf(u,'ttft'),2),dec(mf(u,'e2e'),2),dec(q95(fields(u,'e2e')),2),
                            x['errors'],int(x['delta'].get('num_preemptions_total',0)),int(x['delta'].get('request_success_total',0))])
    book.data('连续运行','轮换负载和固定请求的实际运行记录'if ch==11 else '三种卡数下连续轮换负载的逐批结果',
              '剔除预热记录。每行的 TTFT、完整耗时和 P95 只基于当前一批请求，以 ms 计。报告的同类请求 P95 在合并所有对应请求后计算。',
              '服务编号|输入|轮次|并发|输入量|输出量|总输出|批耗时（s）|token/s|TTFT|完整耗时|P95|异常|抢占|成功',
              soakdata,'17 10 9 9 10 10 11 16 14 12 13 12 9 9 9','soak.jsonl'+(' · sentinel.jsonl' if ch==11 else''),None,2,
              'soaktb11 fixed11'if ch==11 else'soaktb13 steady13')
def deskdata(book,early=False):
    y=['proofA','proofB','proofC','proofM','proofN','transferA','transferB']
    z=['crossA']if early else['crossA','crossB','flexA','flexB','scopeA','scopeB']
    pairs=[(t,'逐次与合并','_ref','_opt')for t in y]+[(t,p,a,b)for t in z for p,a,b in [
        ('逐次与交互','_raw','_ui'),('逐次与联合','_raw','_joint'),('交互与联合','_ui','_joint')]]
    pairs.extend([('equal',p,'_'+a,'_six')for p,a in [('原方式与组合','ref'),('单动作与组合','one'),('原图与组合','big'),('无约束与组合','free')]])
    if not early:
        pairs.extend((t,'整页与按对象','_limit','_joint')for t in ('scopeA','scopeB'))
        pairs.extend((t,'更换模型','_raw','_joint')for t in ('checkA','checkB'))
        pairs.extend((t,'增加结果检查','_plain','_check')for t in ('watchA','watchB'))
    desc={'saved':'主动保存','unsupported':'不支持','budget':'预算耗尽','repeated':'重复中止','focus':'窗口失焦','time_limit':'超时'}
    summ=[];body=[];full=[];bmap={}
    def aggregate(nm,kind,vr,first,last,ranges=None):
        a,b=zip(*vr)
        c,d=zip(*keep(vr))
        u,v=sumf(c,'total_s'),sumf(d,'total_s')
        x,y=countfull(c,3),countfull(d,3)
        nn=len(summ)+5
        k=partition(vr)
        blocks=ranges or [(first,last)]
        assert sum(j-i+1 for i,j in blocks)==len(vr)
        def total(col,val,fmt='int'):
            cells=','.join(f"'同题配对'!{col}{i}:{col}{j}"for i,j in blocks)
            return expr(f"SUM({cells})",val,fmt)
        summ.append([nm,kind,k[0],total('E',k[1]),total('F',k[2]),total('G',k[3]),
                     expr(f'D{nn}-F{nn}',k[4],'int'),expr(f'E{nn}-F{nn}',k[5],'int'),
                     expr(f'C{nn}-D{nn}-E{nn}+F{nn}',k[6],'int'),total('J',u,'f3'),total('K',v,'f3'),
                     expr(f'J{nn}/K{nn}-1',u/v-1,'p2'),total('L',x,'f3'),total('M',y,'f3'),
                     expr(f'M{nn}/N{nn}-1',x/y-1,'p2'),total('H',sumf(a,'total_s'),'f3'),total('I',sumf(b,'total_s'),'f3')])
    for t,nm,l,r in pairs:
        vr=getpairs(t,l,r);first=len(body)+5
        for u,v in vr:
            i=len(body)+5;ok=u['score']*v['score']
            body.append([t,nm,domain[u['domain']],u['id'][:8],u['score'],v['score'],
                 expr(f'E{i}*F{i}',ok,'int'),dec(u['total_s'],5),dec(v['total_s'],5),
                 expr(f'H{i}*G{i}',u['total_s']*ok,'f5'),expr(f'I{i}*G{i}',v['total_s']*ok,'f5'),
                 expr(f'(H{i}+N{i}+P{i})*G{i}',countfull([u],3)*ok,'f5'),
                 expr(f'(I{i}+O{i}+Q{i})*G{i}',countfull([v],3)*ok,'f5'),
                 dec(u['init_s'],5),dec(v['init_s'],5),dec(u['judge_sec'],5),dec(v['judge_sec'],5),
                 desc[u['status']],desc[v['status']],u['run'],v['run'],txt(u['inhash'][:16])])
        bmap[t,l,r]=(first,len(body)+4,vr)
        aggregate(t,nm,vr,first,len(body)+4)
    l,r='_ref','_opt';pp=[bmap[t,l,r]for t in y[:3]]
    aggregate('三轮合计','逐次与合并',flat([j[2]for j in pp]),pp[0][0],pp[2][1])
    if not early:
        for k,title,l,r0 in [('cross','交叉两轮','_raw','_joint'),('flex','校验两轮','_raw','_joint'),('scope','按对象两轮','_raw','_joint'),('check','换模型两轮','_raw','_joint'),('watch','结果检查两轮','_plain','_check')]:
            vv=[bmap[k+suffix,l,r0]for suffix in 'AB']
            aggregate(title,'逐次与联合'if k!='watch'else'增加结果检查',flat([q[2]for q in vv]),None,None,[q[:2]for q in vv])
    if not early:
        from dashboard import task_view
        task_view(book,summ)
    book.data('交付速度','同批成功文件的完成速度与统计边界',
              '同题计时仅包括两边都通过的工作。全程加回准备和独立评分。所有用时以秒计，最右两列计入失败。首次对照和调整后复测分别列示。低于 100% 的增幅标色。',
              '轮次|对照方式|尝试对|原通过|新通过|共同通过|仅原|仅新|均未通过|原同题|新同题|执行增幅|原全程|新全程|全程增幅|原全部执行|新全部执行',
              summ,'16 20 11 11 11 12 10 10 11 13 13 15 13 13 15 15 15','visits 与 desktop · 按输入摘要和题号配对',None,2,
              'paired20 limits20 vary20'+(''if early else' speed91 robust91 scopeall20 transfermodel20'),[(11,1),(14,1)])
    book.data('同题配对','每次起始文件、判分和用时的成对记录',
              '各轮次按原始文件独立配对。共同为 1 的行计入配对，未配对成功的行在汇总列记 0，原始用时仍保留。执行、准备和判分均以秒计。',
              '轮次|对照方式|应用|题号前缀|原通过|新通过|共同|原执行|新执行|原同题|新同题|原全程|新全程|原准备|新准备|原判分|新判分|原终态|新终态|原记录|新记录|原件摘要',
              body,'16 20 13 13 10 10 9 13 13 13 13 13 13 13 13 13 13 14 14 19 19 21','visits 各组 · 行内原件摘要前 16 位',None,4,'panel20 cases20 failend20')
    topics=[]
    for p in sorted((RAW/'visits').glob('*.jsonl')):
        t=p.stem;records=visits(t)
        for x in records:
            assert x['nops']<=12 and x['rounds']<=12 and x['nops']+bad([x])<=12
            f=x.get('file_score')
            assert f is None or f==x['score']or x['status']=='unsupported'
            full.append([t,domain[x['domain']],txt(x['id'][:8]),x['score'],'—' if f is None else f,desc[x['status']],
                         x['width'],x['cap'],x['rounds'],x['nops'],bad([x]),errors([x]),x['htoks'],x['otoks'],
                         *[dec(x[k],5)for k in ['total_s','init_s','judge_sec','model_s','img_s','exec_s']],
                         int(x.get('used_one_by_one',False)) if t.startswith(('flex','scope','check')) and not t.endswith('_raw')else'—',
                         txt(x['inhash'][:16]),txt(x['outhash'][:16]),x['id']])
        topics.append([t,len(records),sumf(records,'score'),percent(sumf(records,'score')/len(records)),*explain(records),
                       sumf(records,'rounds'),sumf(records,'nops'),bad(records),errors(records),*map(lambda x:dec(x,3),strip(records))])
    book.data('全部执行组','从首次放宽动作数到对照复测的全部执行组',
              '保留每次设置的完整任务清单。动作报错含明确返回不支持的命令，解析失败按无有效回复的轮次计。时间为本组累计秒数。',
              '执行编号|任务数|通过数|通过率|主动保存|重复中止|不支持|耗尽|轮数|动作数|解析失败|执行报错|模型|图像|动作|其他|执行总计',
              topics,'23 10 10 12 12 12 11 9 9 10 11 11 14 12 12 12 14','visits 各组 · audit.py',None,1,'pilot20 improve20 equal20')
    book.data('逐项执行','桌面实际调用、终止状态和产物摘要',
              '图宽和动作上限记录初始设置。实验判定对不支持按 0 计，独立文件分列仅对每个文件都调用评分的组填写。时间单位为秒。末列保留完整任务编号。',
              '执行编号|应用|题号前缀|判定|文件分|结束|图宽|动作上限|轮数|动作数|解析失败|执行报错|输入量|输出量|用时|准备|判分|模型|图片|动作|回到逐次|原件摘要|产物摘要|完整任务编号',
              full,'23 14 14 9 9 13 9 11 9 9 10 10 11 11 13 13 13 13 13 13 10 20 20 42','visits/*.jsonl · 哈希值截取前 16 位',None,3,'mech20 account20')
    if not early:
        from editnotes import extra20
        extra20(book)
    xwire=[]
    for r in selected('wire14','wire'):
        xwire.append([r['s'],r['chunk'],r['rep']+1,r['sizes'][0],dec(r['metrics']['time_to_first_token_seconds_sum'],5),dec(r['ttft'],5),
            dec(r['metrics']['request_decode_time_seconds_sum'],5),dec(r['cpu'],5),dec(r['elapsed'],5),
            dec(1000*(r['events'][-1][1]-r['ttft'])/63,3),txt(r['q'][:14]),txt(r['a'][:14])])
    book.data('流式接收','相同响应在两种读取方式下的实际耗时',
              '首行和读取上限以字节计。服务端与客户端均从各自接收或提交的时刻开始计时，TPOT 以 ms 计，其余时间以秒计。服务端数据取单请求的直方图增量。',
              '输入长度|读取上限|轮次|首行大小|服务首响|客户端首响|服务生成|线程 CPU|总时长|TPOT|输入摘要|输出摘要',
              xwire,'15 12 9 14 14 15 14 13 14 12 19 19','wire14/wire.jsonl',None,2,'wire20 drain20')
    xpref=[]
    for t in (['wire14','wirek14'] if early else ['wiren14','wire14','wirek14']):
        for q in rows(t,'prefix'):
            xpref.append([t,q['s'],q['rep']+1,q['test'],q['at'] if q['test']not in ('same','cold')else'—',hit(q),percent(hit(q)/q['s']),q['n'],dec(q['ttft'],3),dec(q['wall'],5),txt(q['q'][:14])])
    book.data('前缀访问','改变输入位置后的实际块命中',
              '每种输入长度依次提交原文、末尾修改、原文、中间修改和前部修改。位置从 0 开始计，命中量按 token 计。TTFT 以 ms 计，全程为秒。',
              '编号|输入量|轮次|条件|位置|命中量|命中率|输出量|TTFT|全程|输入摘要',xpref,'15 12 10 14 11 13 14 11 14 14 20','prefix.jsonl · sessions.py','firstsec20',2,'' if early else'block20 at20')
    poole=[]
    for t in ['pool6','poolk6']:
        for q in rows(t,'pool'):
            a=q['rows']
            poole.append([t,q['rep']+1,q['index'],q['case'],q['b'],sumf(a,'s'),sumf(a,'n'),hit(q),int(q['delta'].get('num_preemptions_total',0)),dec(q['sec'],4),dec(mf(a,'ttft'),3),dec(q95(fields(a,'e2e')),3)])
    book.data('固定显存池','固定容量时的逐批命中和抢占',
              '每组使用相同的业务输入及请求顺序。命中计数取整批前后差，耗时为整批秒数，TTFT 与完整响应 P95 以 ms 计。',
              '服务编号|轮次|次序|类别|并发|输入总量|输出总量|命中总量|抢占|耗时|TTFT|完成 P95',
              poole,'15 10 10 14 9 13 13 13 9 13 14 15','pool6、poolk6 · pool.jsonl',None,2,'reserve20 drop20')
    if not early:
        from replay20 import recovery_sheet
        recovery_sheet(book)
    lookup=[]
    for t,n in [('noc14','search'),('long14','search'),('kc14','search'),('lb14','far'),('lk14','far')]:
        for q in rows(t,n):
            lookup.append([t,q['lines'],q['session'],q['turn'],q['pos'],q['s'],q['n'],q['shared'],hit(q),txt(q['gold']),txt(q['answer']),int(q['hit']),dec(q['elapsed'],4)])
    book.data('会话查询','原始输入、工单位置和不同版本对应的返回值',
              '共同前缀是输入比较值，命中量取服务计数。参考码和模型回答按文本保留前导零。正确取 1，错误取 0，耗时为秒。',
              '编号|记录数|会话号|轮次|位置|输入量|输出量|共同前缀|命中量|参考码|回答|正确|耗时',lookup,'16 11 10 10 11 12 10 12 11 13 14 10 14','search 与 far · 每个会话逐轮记录',None,2,'seek20 far20')
    loc=[]
    for t,name,l in [('choice4','中文','zh'),('choice5','英文','en')]:
        for c in rows(t,'language_'+l):
            for a in c['rows']:
                ords=a.get('sort')
                loc.append([name,c['mode'],a['i']+1,a['s'],a['n'],a['gold'],a['pred'],int(a['hit']),a.get('matched','—'),
                 percent(a['coverage'])if ords else'—',dec(a['margin'],3)if ords else'—',ords.index(a['gold'])+1 if ords else '—',
                 int(a['eligible'])if ords else '—',dec(a['client'],4),c['idx']//4+1,dec(c['wall'],4) if a['i']==c['idx']else'—',txt(a['id'][:14])])
    book.data('段落定位','LongBench 段落检索的逐项证据',
              'all 为全文，three 为前三段，gate 按条件选择。“可缩短”列表示规则给出的判断。四题一批，批耗时只在每批第一行填写，各时间以秒计。',
              '任务|方式|序号|输入|输出|参考段|回答段|正确|匹配数|覆盖率|首二比值|真实排名|可缩短|单题耗时|批号|批耗时|样本摘要',
              loc,'14 13 10 11 10 10 10 9 10 12 13 11 11 13 10 13 20','choice4、choice5 · language_zh、language_en',None,3,'read20' if early else'route20 whichroute20')
    sched=[]
    for t in ('fifo6','prio6','fifo7','prio7','fair15','shares15'):
        file={'fair15':'quota','shares15':'shares'}.get(t,'admission')
        for a in selected(t,file):
            for z in a['rows']:
                sched.append([t,a.get('test',file),a['mode'],a['rep']+1,z.get('j',z.get('i')),z['category'],z['s'],z['n'],
                   dec(1000*z['at'],3),dec(1000*z['submit'],3),dec(1000*(z['submit']-z['at']),3),dec(z['first_ms'],3),
                   dec(1000*((z.get('done',z.get('end')))-z['at']),3),txt(z['q'][:14])])
    book.data('调度时序','连续接纳、紧急请求和入口配额的逐次时间线',
              '计划到达与实际提交以批次开始为原点。入口等待、首响和结束为相对计划到达的经过时间，均以 ms 计。每条请求按原定序号关联。',
              '服务|负载|方式|轮次|序号|类别|输入|输出|到达|提交|入口等待|首响|结束|输入摘要',sched,
              '15 15 17 9 9 13 11 10 13 14 14 14 14 20','admission、quota、shares',None,3,'continuous20 urgent20 quota20 shares20')
    trail=[]
    for x in rows('dia7','dialogs'):
        for z in x['trail']:
            m=z.get('model')
            trail.append([x['mode'],x['sid'],x['lines'],z['idx'],z['seq'],z['decision'],txt(z['expected']),txt(z['visible']),
                m is not None,txt(m['reply'] if m else'—'),z.get('correct','—'),x['success'],dec(1000000*z['tool_sec'],2),dec(m['sec'],4)if m else'—'])
    book.data('工具状态','每次工具返回时的业务版本和模型读取结果',
              '是否调用和是否正确分开保留。没有触发本轮推理时，模型回复与推理时长留横线。规则用时为微秒，模型用时为秒，处理码按字符串显示。',
              '方式|会话号|资料行数|次序|版本|处理决定|参考码|当前码|调用模型|模型回答|本轮正确|会话通过|规则用时|模型用时',
              trail,'23 10 11 9 9 14 13 13 11 13 11 11 14 14','dia7/dialogs · inventory/state',None,2,'events20 changes20 live20')
    pic=[]
    for t in ('imgbench','imgfresh'):
        for z in rows('desktop',t):
            pic.append([t,z['id'][:8],z['width'],z['kind'],z['count'],z['chars'],z['n'],z['output'],int(z['delta'].get('mm_cache_hits_total',0)),
                hit(z),dec(z['prep'],3),dec(z['ttft'],3),dec(z['ms'],3),txt(z['digest'][:14])])
    book.data('画面复用','重新启动前后两组画面处理的逐次记录',
              'imgbench 是执行任务后继续使用的服务，imgfresh 重新启动。图像大小以字节计，准备、首响、整次请求以 ms 计。输入输出为实际 token 数。',
              '记录|任务前缀|图宽|步骤|图像大小|编码字符|输入|输出|图命中|前缀量|准备|首响|总时长|图像摘要',
              pic,'16 14 10 14 12 12 10 10 10 12 12 13 13 20','desktop/imgbench 与 imgfresh',None,2,'screen20 picture20 newimg20')
def main():
    k=int(sys.argv[1]);rev=sys.argv[2] if len(sys.argv)>2 else 'release'
    q=Book(k,rev)
    if k==20:deskdata(q)
    else:excel_time(q)
    descriptions={
        11:'优先复核单卡 18 组吞吐、90 对批次与两套完整题集。逐批计时将按块接收的复测单列，连续运行另含 320 轮固定输入记录。',
        13:'在同一组物理卡内对照双卡、四卡、八卡。首次对照有 54 组和 270 对批次。按块复测、不同切分、端到端计时与逐题评分分别核对。',
        20:'任务完成速度只比较同题共同通过的文件，成功数按全部尝试统计。文件操作来自 OSWorld 单文件子集及本地办公软件工具，未覆盖完整虚拟机任务。'}
    q.finish(descriptions[k])
if __name__=='__main__':main()
