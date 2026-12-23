"""Extra editable worksheet records for the long-input tests, matched three-arm series and large model measurements."""
from sheets import *
from boundary import readedge
from cohorts import holdpanel,conditions
def extension(book):
    n=1 if book.ch==11 else 2
    tagid=str(book.ch)
    ending='15'if n==1 else'23'
    tags=['e'+a+ending for a in ('b','2','3')]
    raw=[readedge(t)for t in tags]
    entries=[]
    for k in (0,1):
        for x,y,z in zip(*(j[k]for j in raw),strict=True):
            idx=5+len(entries)
            assert x['q']==y['q']==z['q']
            entries.append(['原五条复测'if k==0 else'新工单',x['rep']+1,x['s'],x['n'],*[dec(v['sec'],6)for v in (x,y,z)],
                *[expr(f'E{idx}/{col}{idx}-1',x['sec']/v['sec']-1,'p2')for col,v in [('F',y),('G',z)]],
                *[dec(v['ttft'])for v in (x,y,z)],*[dec(acceptance([v])['per'],3)for v in (y,z)],txt(x['q'][:18])])
    book.data('长输入边界','固定工单后单独改变回答长度',
        '时间取客户端完整请求，以秒计。TTFT 单位为 ms。接收量按每次验证实际接收的候选数计算。前五条沿用原有工单，未进入新工单的统计。',
        '来源|序号|输入|输出|原版用时|两步用时|三步用时|两步增幅|三步增幅|原 TTFT|两步 TTFT|三步 TTFT|两步接收|三步接收|输入摘要',entries,
        '18 9 10 10 15 15 15 13 13 14 14 14 13 13 23',' · '.join(tags)+' / edge.jsonl',None,2,'edge'+tagid,[(7,.2),(8,.2)])
    entries=[];summary=[]
    for n in ([1] if book.ch==11 else [2,4,8]):
        data=holdpanel(n)
        for b,s,m in conditions:
            for j in range(3):
                tags=[f'h{n}b{j}m{k}'for k in (0,2,3)]
                order=' → '.join({'0':'原版','2':'两步','3':'三步'}[t[-1]]for t in sorted(tags,key=lambda u:tag(u)['ts']))
                begin=len(entries)+5
                groups=[[q for q in selected(t,'hold')if loadkey(q)[:3]==(b,s,m)]for t in tags]
                for x,y,z in zip(*groups,strict=True):
                    i=5+len(entries)
                    entries.append(['ABC'[j],b,s,m,x['rep']+1,order,dec(x['sec'],6),dec(y['sec'],6),dec(z['sec'],6),
                        *[expr(f'B{i}*D{i}/{col}{i}',v['tps'],'f3')for col,v in zip('GHI',[x,y,z])],
                        *[expr(f'{col}{i}/J{i}-1',v['tps']/x['tps']-1,'p2')for col,v in [('K',y),('L',z)]],
                        *tags,txt(hashlib.sha256(''.join(fields(x['rows'],'q')).encode()).hexdigest()[:18]),n])
                end=4+len(entries);r=5+len(summary)
                assert end-begin==7
                two,three=[data[(b,s,m)][k][j]for k in (2,3)]
                def ref(col):return f"'轮换逐批'!{col}{begin}:{col}{end}"
                summary.append(['ABC'[j],b,s,m,order,
                        *[expr('MEDIAN('+ref(c)+')',v,'f3')for c,v in zip('JKL',[two['a'],two['b'],three['b']])],
                        *[expr(f'{c}{r}/F{r}-1',v['gain'],'p2')for c,v in [('G',two),('H',three)]],
                        *[expr('COUNTIF('+ref(c)+',">=0.2")',sum(a>=.2 for a in v['rep']),'int')for c,v in [('M',two),('N',three)]],n])
    book.data('轮换分组','轮换服务启动次序后三个独立输入组的复测',
              '每组对同一负载各做八批正式测量。吞吐单位为 token/s，增幅按吞吐中位数相除后减一，两列达标数按对应批次达到 20% 计数。',
              '组别|并发|输入|输出|启动顺序|原吞吐|两步吞吐|三步吞吐|两步增幅|三步增幅|两步达标|三步达标|卡数',summary,
              '10 9 10 10 28 14 14 14 14 14 12 12 9','hold.jsonl · env/hold.sh · src/hold.py',None,2,('hold11'if n==1 else'hold13 repeatwide13'),[(8,.2),(9,.2)])
    book.data('轮换逐批','原版、两步和三步按请求摘要匹配的计时明细',
              '同一行三次提交的输入序列、并发和要求的输出长度相同。用时单位为秒。相同数量的输出 token 除以对应耗时，得到每批的吞吐。',
              '组别|并发|输入|输出|批次|启动顺序|原版用时|两步用时|三步用时|原吞吐|两步吞吐|三步吞吐|两步增幅|三步增幅|原编号|两步编号|三步编号|输入摘要|卡数',
              entries,'10 9 10 10 9 28 15 15 15 14 14 14 14 14 14 14 14 23 9','hold.jsonl',None,2,'hold'+tagid,[(12,.2),(13,.2)])
    shardcheck(book)
    if book.ch==11:morearch(book)
    else:
        bigruns(book)
        if "pressure13" in book.specification["tables"]:underload(book)
        if "serial235" in book.specification["tables"]:sequence_sheet(book)
        if "meter235" in book.specification["tables"]:
            reading_sheet(book)
            totals235(book)
        if "sortrestore235" in book.specification["tables"]:restoration_sheet(book)
        if "form235" in book.specification["tables"]:recheck_outputs(book)
        if "range235" in book.specification["tables"]:range_sheet(book)
def shardcheck(book):
    a=jo(RAW/'inventory/dense235.json');b=rows('inventory','verify235')
    assert len(b)==len(a['shards'])==118
    x={v['file']:v for v in b}
    entries=[]
    for i,row in enumerate(a['shards'],1):
        v=x[row['file']]
        assert v['complete'] and row['remote_digest']==v['sha256']and row['header_hash']==v['header_hash']
        assert row['pos']+row['head']==v['bytes'] and row['n']==v['tensors']
        entries.append([i,v['file'],v['tensors'],v['bytes'],v['head'],expr(f'D{i+4}-E{i+4}',row['pos'],'int'),dec(v['seconds'],3),
          txt(v['header_hash']),txt(v['sha256']),txt(row['remote_digest']),expr(f'IF(I{i+4}=J{i+4},1,0)',1,'int')])
    book.data('完整分片','大规模检查点逐个分片与独立下载文件的核对',
        '容量单位为字节。核对时间是单个分片在本地的用时，核对过程有并行读取，不能相加作为整次耗时。末列为 1 表示文件摘要相符。',
        '序号|文件名|张量数|文件总量|头部|数据区|核对秒数|头部 SHA256|文件 SHA256|公开文件清单 SHA256|相符',entries,
        '9 39 11 17 12 17 12 40 42 42 9','inventory/dense235.json · verify235.jsonl',None,2,'largeextra11'if book.ch==11 else'real235')
def morearch(book):
    from archcheck import architectures,audits,reextract,classlabels
    log=[];checks=[]
    for label,s,t in architectures():
        for ds,dsname in [('ceval','C-Eval'),('gsm','GSM8K')]:
            for v in answers(t,ds):
                log.append([label,dsname,t,v['i'],v['subject'],txt(v['gold']),txt(v['pred'] or '—'),int(v['hit']),v['s'],v['n'],v['stop'],dec(v['sec'],4),txt(v['q'][:18]),txt(v['a'][:18])])
    book.data('结构接入','不同结构的两套完整题集和回答状态',
        '选择题只接收指定选项字母，数学题按末行标记和数值评分。耗时单位为秒，多线程同时答题时各条时长不相加计算服务速度。横线表示无法提取。',
        '结构|题集|服务编号|题号|学科|参考值|提取值|得分|输入|输出|结束原因|用时|输入摘要|输出摘要',log,
        '17 12 16 10 25 16 15 10 10 10 13 14 22 22','ceval.jsonl · gsm.jsonl · src/quality.py',None,3,'whole11')
    for lab,a,b in audits():
        for first,v in reextract(a,b):
            recovered=v['pred']is None
            checks.append([lab,b,v['i'],txt(v['gold']),txt(first['pred']or'—'),txt(v['pred']or'—'),int(v['same']),int(recovered),v['stop'],classlabels[v['mode']],
                txt(v['restore']if recovered and v['restore']is not None else'—'),int(recovered and v['restored_hit']),
                txt(v['last']if recovered and v['last']is not None else'—'),int(recovered and v['last_hit']),v['tail_chars'],v['num_spans'],a,txt(v['q'][:18])])
    book.data('末行检查','另起服务以同一提示重新生成后的答案格式诊断',
        '全文相同按生成 ID 序列摘要判断。只在严格提取未成功的回答中列出两种额外取数结果。附加规则没有改变任何正式题集的分数。',
        '结构|复测编号|题号|参考值|原提取|复测提取|全文相同|未提取|结束原因|格式|末行候选|相符|末尾数值|相符|末行字符|数值段数|原编号|输入摘要',checks,
        '17 16 10 16 15 15 11 11 13 22 14 9 16 9 12 11 16 22','src/residue.py · fmtDense fmtSparse fmtText / gsm.jsonl',None,3,'markers11')
def bigruns(book,deploy=None):
    from fullscale import whole235,deploy235,prior235,ranklog
    deployments=deploy235 if deploy is None else deploy
    ranks=[];tasks=[];judged=[]
    for t,lab in deployments:
        info=whole235(t)
        plan=prior235(t)
        for j,(name,(volume,when))in enumerate(ranklog(t).items()):
            p=plan[j]if plan else None
            i=5+len(ranks)
            ranks.append([lab,t,info['processes'],name,p['count']if p else'—',dec(p['est'],5)if p else'—',
                 dec(volume,2),expr(f'G{i}-F{i}',p['gap'],'f4')if p else'—',dec(when,3),dec(info['ready'],3),info['cache']])
        for source in ['strong','regular']if t in ('mainTP','mainEP')else['strong']:
            for r in rows(t,source):
                i=5+len(tasks);n=r['n']*r['b'];u=r['rows']
                tasks.append([lab,t,source,r['kind'],r['b'],r['s'],r['n'],r['rep']+1,dec(r['sec'],5),n,
                    expr(f'J{i}/I{i}',r['tps'],'f3'),dec(mf(u,'ttft'),3),dec(mf(u,'tpot'),3),txt(hashlib.sha256(''.join(fields(u,'q')).encode()).hexdigest()[:18])])
        for r,y in zip(answers('mainTP','ceval'),answers(t,'ceval'),strict=True):
            assert r['q']==y['q'] and r['gold']==y['gold']
            judged.append([lab,t,y['i'],y['subject'],txt(y['gold']),txt(y['pred']or'—'),int(y['hit']),txt(r['pred']or'—'),int(r['hit']),int(r['a']==y['a']),y['n'],y['stop'],txt(y['q'][:18])])
    book.data('大模型分段','235B 检查点中各进程的分段计划与实际装载占用',
        '预估与计划差仅对按完整层分段的配置填写。占用单位为 GiB。装载与就绪的计时单位为秒。就绪时间和 KV Cache 为服务级记录，同组不能累加。',
        '布局|编号|卡数|进程|层数|预估|装载占用|实际减预估|装载耗时|服务就绪|KV Cache',ranks,
        '17 15 9 18 10 14 14 16 15 16 17','inventory/ppplan.json · runner.json · service.log',None,2,'real235')
    book.data('大模型请求','235B 检查点各部署方式在相同输入下的计时',
        '输入输出按 token 计，TTFT、TPOT 按批内请求取中位数，单位为 ms。批次 0 对应预热。首次提交取 strong 的单路报告预热，仅在实际计时批次内汇总吞吐。',
        '布局|编号|系列|任务|并发|输入|输出|批次|耗时（s）|总输出|token/s|TTFT|TPOT|输入摘要',tasks,
        '17 15 13 13 10 10 10 10 16 12 16 14 14 22','strong.jsonl · regular.jsonl · src/measure.py',None,3,'actual235 eptp235')
    book.data('大模型答题','235B 检查点在不同分段配置下的逐题对照',
        'C-Eval 全部 1346 题按题号、参考答案及输入序列摘要与 TP8 核对。横线表示未提取到单一选项。全文相同按输出 token 序列的完整摘要比较。',
        '布局|编号|题号|学科|参考值|提取值|得分|TP8 选项|TP8 得分|全文相同|输出|结束原因|输入摘要',judged,
        '17 15 10 27 12 12 10 13 13 12 10 13 23','ceval.jsonl · src/quality.py',None,2,'actual235')
def underload(book):
    from loadtest import views235,series235,gauge235,biggest_pause,preempt_records
    records=[];items=[];events=[];stalls=[]
    for t,label in views235:
        for n,seq in series235(t).items():
            for row in seq:
                assert row['n']==384 and row['s']==7808
                i=5+len(records)
                u=row['rows'];part=row['delta']
                idx,at,when,seconds=biggest_pause(row)
                assert all(d['events']==len(d['t']) for d in u)
                item=u[idx]
                seq=sum(v[0]for v in item['t'][:at])
                stalls.append([label,n,row['rep']+1,idx+1,seq,dec(when,5),dec(when+seconds,5),expr(f'G{i}-F{i}',seconds,'f4'),
                               int(part['num_preemptions_total']),txt(item['q'][:18])])
                for l,r,c,m,z,run,waiting in preempt_records(row):
                    ratios={after:stat['kv_cache_usage_perc']for after,stat in row['gauges']}
                    events.append([label,n,row['rep']+1,dec(l,4),dec(r,4),c,m,z,run,waiting,dec(ratios[l]*100,4),dec(ratios[r]*100,4)])
                records.append([label,t,n,row['rep']+1,row['s'],row['n'],expr(f'C{i}*(E{i}+F{i})',n*8192,'int'),
                     dec(row['sec'],5),expr(f'C{i}*F{i}/H{i}',row['tps'],'f3'),int(part['num_preemptions_total']),
                     int(part.get('prefix_cache_hits_total',0)),dec(max(fields(u,'ttft'))/1000,4),dec(mf(u,'ttft')/1000,4),
                     int(gauge235(row,'num_requests_running')),dec(100*gauge235(row,'kv_cache_usage_perc'),2),
                     txt(hashlib.sha256(''.join(fields(u,'q')).encode()).hexdigest()[:18])])
                for j,e in enumerate(u):
                    items.append([label,n,row['rep']+1,j+1,dec(1000*(e['offset']-row['origin']),3),dec(e['ttft'],3),
                                 dec(e['e2e'],3),dec(e['done']-row['origin'],5),e['events'],e['s'],e['n'],txt(e['q'][:18]),txt(e['a'][:18])])
    book.data('六卡长请求','原装载和精简装载在上下文容量边界的整批表现',
        '单批用时、最迟首响、首响中位数以秒计。最大在运行数和 KV 占用按实测采样取峰值，抢占与前缀命中量均为计数器之差。',
        '配置|编号|并发|轮次|输入|输出|满长需求|整批用时|token/s|抢占|前缀命中|最迟首响|首响中位数|最大在运行数|KV 占用（%）|输入摘要',records,
        '16 17 10 10 10 10 14 14 15 10 13 14 16 18 18 23','load6orig · load6lean · pressure.jsonl',None,2,'pressure13')
    book.data('长请求明细','相同六段流水中每条长请求的接收记录',
        '发送偏移、TTFT 和完整请求耗时均以 ms 计，结束时刻以整批开始提交为零点，单位为秒。请求在客户端提交的次序由编号表示。',
        '配置|并发|轮次|编号|发送偏移|TTFT|完整用时|结束时刻|接收次数|输入|输出|输入摘要|输出摘要',items,
        '16 9 9 9 14 17 17 15 12 10 10 23 23','src/pressure235.py · pressure.jsonl',None,3,'pressure13 order235')
    book.data('输出间隔','逐批核查单条请求中最长的输出停顿',
        '从每批各请求的相邻两次非空接收中取最大间隔。位置为停顿前收到的 token 数，时间按秒记录，以开始采集本批指标为零点。编号和输入摘要可用于对照另一配置的同一条输入。',
        '配置|并发|轮次|请求编号|位置|前次接收|后次接收|间隔|抢占|输入摘要',stalls,
        '16 9 9 12 12 16 16 13 10 24','pressure.jsonl · rows[*].t · offset',None,3,'pause235')
    book.data('抢占区间','按服务采样区间还原每次抢占前已收到输出的请求数',
        '起点和终点以秒计，零点与输出间隔表相同。已开始逐条检查区间起点之前的首个 token，已结束检查区间终点之前的请求记录。运行与等候取终点时的设备服务计数。',
        '配置|并发|轮次|起点|终点|抢占增量|已开始|已结束|运行|等候|起点占用（%）|终点占用（%）',events,
        '16 10 10 16 16 13 13 13 10 10 19 19','pressure.jsonl · gauges · 服务计数',None,3,'pause235')
def crosschecks(book,n):
    from crosstext import trans_data
    examples=[];check=[]
    label=str(book.ch)
    for h,desc in [('l','主模型'),('s','较小模型')]:
        a,b,data=trans_data(n,h)
        for k,aa,bb in data:
            for x,y in zip(aa,bb,strict=True):
                i=5+len(examples)
                pair=compare([x],[y],k)
                early=[sum(t['eos']in z['ids'] for z in t['rows'])if k=='GSM8K'else'—'for t in (x,y)]
                examples.append([desc,k,x.get('s','随题目'),x['n'],x['b'],x['rep']+1,pair['tokens'],dec(x['sec'],6),dec(y['sec'],6),
                                 expr(f'G{i}/H{i}',x['tps'],'f2'),expr(f'G{i}/I{i}',y['tps'],'f2'),expr(f'K{i}/J{i}-1',pair['gain'],'p2'),
                                 pair['same'],*early,a,b])
                if k=='GSM8K':
                    for seq,left,right in zip(x['qids'],x['rows'],y['rows'],strict=True):
                        assert left['q']==right['q']
                        check.append([desc,x['b'],x['rep']+1,seq,left['s'],left['n'],txt(left['q'][:18]),
                                      dec(left['ttft'],3),dec(right['ttft'],3),dec(left['e2e'],3),dec(right['e2e'],3),left['a']==right['a'],
                                      x['eos']in left['ids'],y['eos']in right['ids'],txt(left['a'][:18]),txt(right['a'][:18])])
    assert len(examples)==100 and len(check)==180
    book.data('跨模型逐批','另一组工单及未裁剪题面的服务性能',
             '固定模型和物理卡，在每批相同的输入上对照原版和投影合并加两步预测。用时为秒，吞吐为 token/s。结束标记仅检查数学题定长输出。按相同模型、并发和长度的吞吐分别取中位数后计算正文增幅。',
             '模型|内容|输入|输出|并发|批次|输出总量|原耗时|新耗时|原吞吐|新吞吐|批次增幅|全文相同|原含结束|新含结束|原服务|新服务',
             examples,'15 13 13 10 9 9 12 14 14 12 12 14 12 12 12 12 12','x'+str(n)+'{l,s}{r,v} / newticket · mathprefix',None,3,'othertext'+label,[(11,.2)])
    book.data('原题用时','逐题检查固定 64 个输出 token 的数学题计时',
             '题号为 GSM8K 测试集的文件行号，起点为 1。输入与完整答题使用的题面摘要一致。首响与整条请求均按 ms 计。是否含结束标记与固定长度计时单列，完整答案的得分见逐题工作表。',
             '模型|并发|批次|题号|输入|输出|输入摘要|原首响|新首响|原整条|新整条|全文相同|原含结束|新含结束|原输出摘要|新输出摘要',
             check,'15 9 9 10 10 10 23 14 14 14 14 12 13 13 23 23','x'+str(n)+'{l,s}{r,v} / mathprefix · gsm',None,4,'othertext'+label)
def sequence_sheet(book):
    from serialcheck import combos235,prefixsize
    out=[]
    for label,what,original,alternative in combos235():
        for j,(x,y) in enumerate(zip(original,alternative,strict=True)):
            pos=len(out)+5
            prefix=prefixsize(x,y)
            xt,yt=[v['ids'][prefix]if prefix<384 else '—'for v in (x,y)]
            out.append([label,what,j+1,prefix,
               *[expr(f'IF(D{pos}>={n},1,0)',int(prefix>=n),'int')for n in (1,32,128,384)],
               xt,yt,txt(x['q'][:18]),txt(x['a'][:18]),txt(y['a'][:18]),dec(x['ttft'],3),dec(y['ttft'],3)])
    book.data('长输出复验','六段流水在同批重复、倒序与单发时的输出核对',
        '编号使用首次正序提交时的输入位置。连续长度从开头算到第一个分歧前，完全相同为 384。两种装载对照中前者为原装载。首个差异以 token ID 记录，TTFT 单位为 ms。',
        '装载方式|提交次序|编号|连续长度|首个相同|前 32|前 128|全部相同|首差甲|首差乙|输入摘要|输出摘要甲|输出摘要乙|TTFT 甲|TTFT 乙',out,
        '15 18 10 14 13 12 12 13 13 13 24 24 24 14 14','seq6orig · seq6lean · order235.jsonl',None,3,'serial235')
def reading_sheet(book):
    from readresults import reading_pairs,marknames,amounts,recordtags
    summary=[];checks=[]
    for tag,arm in zip(recordtags,reading_pairs(),strict=True):
        label='原装载'if tag=='meter6orig'else'精简装载'
        for batch in rows(tag,'meter'):
            for item in batch['rows']:
                r=item['counts']
                keys=amounts(item)
                rec=[label,batch['rep']+1,item['sheet']+1,marknames[item['kind']]]
                for seq in keys:
                    j=len(checks)+5
                    line,at,uid,val,dk,dv,idmatch,both,count,lookup,got=seq
                    checks.append([*rec,line,at,uid,val,dk,dv,
                                   expr(f'IF(I{j}=G{j},1,0)',idmatch,'int'),expr(f'IF(AND(I{j}=G{j},J{j}=H{j}),1,0)',both,'int'),
                                   count,lookup,expr(f'IF(AND(M{j}=1,N{j}=H{j}),1,0)',got,'int')])
                k=len(checks)+4
                def block(c,m):return expr(f"SUM('逐行摘录'!{c}{k-31}:{c}{k})",r[m],'int')
                summary.append([*rec,batch['batch']+1,item['s'],item['n'],item['finish'],len(r['items']),
                        block('K','id_hits'),block('L','order_hits'),block('O','restored_hits'),r['ordered'],r['reorder'],r['exact'],
                        txt(item['q'][:18]),txt(item['a'][:18])])
    assert len(summary)==192 and len(checks)==6144
    book.data('摘录请求','六段流水按单号核对长输入中的网络读数',
        '每条请求需要 32 个单号及其数值。位置按提取到的数字对次序核对，按号只承认唯一出现且数值对应。逐项相同还要求恰好输出 32 对。原文一致只去掉两端空白。',
        '装载|轮次|表号|摘录方式|批次|输入|输出|终止|数字对|单号正确|逐行正确|按号正确|逐项相同|按号全对|原文一致|输入摘要|输出摘要',summary,
        '14 10 10 14 10 10 10 12 12 13 13 13 13 13 13 24 24','meter6orig · meter6lean · meter.jsonl · 计数链接到逐行摘录',None,4,'meter235')
    book.data('逐行摘录','按回答位置与按工单编号两种方法逐行核对',
        '原行号为 416 行输入中的位置，序号为 32 个目标中的位置。返回单号与数值取回答同一位置的数字对。按号读取整份回答，该单号恰好出现一次才填入数值。无结果用横线表示。',
        '装载|轮次|表号|摘录方式|序号|原行号|目标单号|目标数值|返回单号|返回数值|同单号|同位置全对|出现数|按号查值|按号正确',checks,
        '14 10 10 14 10 11 12 14 13 13 11 14 11 13 13','inventory/readingcards.json · 每条结果中的 answer 和 gold',None,4,'meter235')
def recheck_outputs(book):
    from formatcheck import reading_pairs,marknames,fmtcases,classify,diagnoses,FULL,sampleview
    items=[];examples=[];runs=[]
    packs=[*reading_pairs(),*fmtcases()]
    for title,groupdata in zip(['原装载','精简装载','再验自由','再验限格式'],packs,strict=True):
        for (rep,i,kind),v in groupdata.items():
            rec=[title,rep+1,i+1,marknames[kind]]
            status=sampleview([v]);m=v['counts']
            pos=5+len(items)
            items.append([*rec,*status['parts'],expr(f'SUM(E{pos}:J{pos})',32,'int'),status['from_row'],status['format'],m['ordered'],m['order_hits'],v['n'],v['finish'],txt(v['a'][:18])])
            for z in classify(v):
                if z['category']==0:continue
                examples.append([*rec,z['num'],z['source'],z['serial'],z['ref'],txt(z['digits']or'—'),diagnoses[z['category']],z['found'],z['count'],txt(v['q'][:18])])
    assert len(items)==384
    book.data('数字核对','回到完整回答中逐个查找单号和数值',
        '每行对应一份回答。先按单号查找，不限上行量位数。多前导零要求数值正确，错值与别行相同按完整原表核对。格式指去掉两端空白后符合规定的 32 行形状，整份通过按 32 个数字对的顺序和内容判断。',
        '试验|轮次|表号|摘录方式|'+'|'.join(diagnoses)+'|合计|错值与别行相同|格式|整份通过|逐项正确|输出|终止|输出摘要',items,
        '16 9 9 13 13 13 13 13 13 13 10 18 10 12 12 11 12 23','readingcards.json · meter.jsonl · format.jsonl',None,4,'digits235 form235')
    book.data('异常读数','按单号查找后未能取得对应六位上行量的记录',
        '原行号为输入表中的位置，实际数字按原文保留前导零。来源行按数值在该张表中精确检索，每张表各行数值互不相同。没有命中的情况用横线表示。未命中同名单号或单号重复时不填写实际数字。',
        '试验|轮次|表号|摘录方式|次序|原行号|目标单号|目标数值|实际数字|分类|来源行|单号出现|输入摘要',examples,
        '16 9 9 14 10 11 13 13 16 16 12 13 23','readingcards.json · answer · 目标单号重查',None,4,'digits235 form235')
    for r in rows('guard6lean','format'):
        v=r['rows']
        z=sampleview(v)
        runs.append([r['rep']+1,r['batch']+1,r['turn']+1,'固定格式'if r['flag']else'自由输出',dec(r['sec'],6),len(v),sumf(v,'n'),z['format'],
                      z['values'][1],z['values'][2],z['parts'][2],z['bad_zero'],z['from_row'],int(r['delta'].get('num_preemptions_total',0)),int(r['delta'].get('prefix_cache_hits_total',0))])
    book.data('格式交叉','不提供单号和数值的格式约束与自由输出交替执行',
        '同一批次两次提交的题目、卡组和服务设置相同，轮换自由输出和限定格式的先后顺序。时间为本批墙钟秒数。输出为本批实际返回的 token 数。批内含客户端解码和初次评分，后续离线复核未计时。',
        '轮次|批次|顺序|方式|整批时间|请求|输出|格式通过|整份通过|逐项正确|数值有误|首位零|别行同值|抢占|前缀命中',runs,
        '10 10 10 15 15 10 11 13 13 13 13 12 13 10 13','guard6lean · format.jsonl · src/format235.py',None,3,'form235')
def restoration_sheet(book):
    from formatcheck import reading_pairs,permute_reads
    data=[]
    for label,z in zip(['原装载','精简装载'],reading_pairs(),strict=True):
        cells,turns=permute_reads(z)
        assert len(cells)==1024 and len(turns)==32
        for rep,sheet,seq,raw,key,want,a,b,oa,ob in cells:
            j=len(data)+5
            data.append([label,rep,sheet,seq,raw,key,want,a,b,
                         expr(f'IF(G{j}=H{j},1,0)',oa,'int'),expr(f'IF(G{j}=I{j},1,0)',ob,'int'),
                         expr(f'K{j}-J{j}',ob-oa,'int')])
    book.data('恢复次序','分散单号按原次序提问与排序后提问逐项对照',
        '每次提问使用同一张原表中的相同 32 个单号。原方式按乱序清单提问，新方式先按单号递增提问。两份回答均按单号回填至乱序清单中的位置。查不到唯一读数时记为横线。变化列取 1 表示新取对，取负 1 表示原本正确而本次未取对。',
        '装载|轮次|表号|用户次序|原行号|单号|原表数值|原方式|新方式|原正确|新正确|变化',data,
        '14 10 10 13 11 12 14 14 14 12 12 10','meter6orig · meter6lean · meter.jsonl · 仅使用分散的 32 个单号',None,4,'sortrestore235')

def totals235(book):
    from readresults import recordtags,reading_pairs
    batches=[]
    a,b=reading_pairs()
    for tag,title in zip(recordtags,['原装载','精简装载'],strict=True):
        for t in rows(tag,'meter'):
            pack=t['rows'];c=fields(pack,'counts')
            assert len(pack)==16 and len(set(v['sheet']for v in pack))==16
            i=len(batches);j=i+5;k=i*16+5
            def step(col,val):
                return expr(f"SUM('摘录请求'!{col}{k}:{col}{k+15})",val,'int')
            batches.append([title,t['rep']+1,t['batch']+1,dec(t['sec'],6),len(pack),
                    step('F',sumf(pack,'s')),step('G',sumf(pack,'n')),step('M',sumf(c,'ordered')),
                    step('K',sumf(c,'order_hits')),step('L',sumf(c,'restored_hits')),
                    int(t['delta'].get('num_preemptions_total',0)),int(t['delta'].get('prefix_cache_hits_total',0)),txt(t['salt'][:16])])
    book.data('摘录逐批','相同的 16 张巡检表轮换提问后的整批测量',
        '按实际输出数统计，包括提前结束的回答。每批用时从开始并发提交到全部客户端线程完成初次评分为止，单位为秒。输入、输出、整份正确、逐行正确、按号正确列由“摘录请求”按每批 16 条记录加总。',
        '方式|轮次|批次|整批时间|请求|输入|输出|整份正确|逐行正确|按号正确|抢占|前缀命中|前缀隔离标识',batches,
        '14 10 10 14 10 12 11 13 13 13 10 13 22','meter6orig、meter6lean · meter.jsonl · sec 与 delta',None,3,'meter235')
    paired=[]
    from readresults import marknames
    for p,u in a.items():
        v=b[p]
        i=len(paired)+5
        assert u['q']==v['q']
        m,n=[item['counts'] for item in (u,v)]
        paired.append([p[0]+1,p[1]+1,marknames[p[2]],m['ordered'],n['ordered'],expr(f'E{i}-D{i}',n['ordered']-m['ordered'],'int'),
            m['order_hits'],n['order_hits'],expr(f'H{i}-G{i}',n['order_hits']-m['order_hits'],'int'),int(u['ids']==v['ids']),u['n'],v['n'],txt(u['q'][:18])])
    book.data('摘录配对','同轮、同表和同一提问方式的两份回答',
        '原、新分别代表原装载和精简装载。整份和逐行正确数以按位置每项核对为准。差值均为新减原。输出相同要求返回的每个 token ID 和输出长度全部相同。',
        '轮次|表号|摘录方式|原全对|新全对|整份差值|原逐行|新逐行|逐行差值|输出相同|原长度|新长度|输入摘要',paired,
        '10 10 14 11 11 13 12 12 13 13 11 11 23','meter6orig · meter6lean · 以输入摘要和轮次配对',None,3,'meter235')
def range_sheet(book):
    from rangecheck import range_runs,bound_details,range_service,marknames,scope_names,arms_names
    a,b=range_runs()
    trials=[];keyrows=[];items=[]
    for r in rows(range_service,'range'):
        mode=int(r['constrained']);v=r['rows'];i=r['sample']
        ok,zero,complete,good,ids=bound_details(v)
        trials.append([scope_names[i],r['batch']+1,r['turn']+1,arms_names[mode],dec(r['sec'],6),sumf(v,'n'),ok,zero,complete,good,ids,
                      int(r['delta'].get('num_preemptions_total',0)),int(r['delta'].get('prefix_cache_hits_total',0))])
    for (cohort,n,k),x in a.items():
        y=b[cohort,n,k]
        label=[scope_names[cohort],n+1,marknames[k]]
        p=5+len(keyrows)
        for j,(uid,ref)in enumerate(x['gold']):
            r=5+len(items)
            ret=[]
            for req in (x,y):
                pairs=req['counts']['items']
                if j<len(pairs):
                    code,num=pairs[j]
                    ret.extend((txt(f'{code:04d}'),txt(f'{num:06d}')))
                else:ret.extend((None,None))
            def hit(prefix,after,sample):
                z=sample['counts']['items']
                right=int(j<len(z)and z[j]==[uid,ref])
                return expr(f'IF(AND({prefix}{r}=TEXT(F{r},"0000"),{after}{r}=TEXT(G{r},"000000")),1,0)',right,'int')
            items.append([*label,j+1,x['positions'][j]+1,uid,ref,*ret,hit('H','I',x),hit('J','K',y)])
        end=len(items)+4
        def total(letter,q):return expr(f"SUM('首位逐行'!{letter}{end-31}:{letter}{end})",q['counts']['order_hits'],'int')
        u,v=[bound_details([z])for z in [x,y]]
        keyrows.append([*label,u[1],v[1],u[2],v[2],total('L',x),total('M',y),expr(f'I{p}-H{p}',v[3]-u[3],'int'),txt(x['q'][:18])])
    assert len(items)==3072 and len(keyrows)==96 and len(trials)==12
    book.data('首位逐批','新旧两组巡检表上限制首位的两种生成方式',
        '先运行 16 张原表，换 16 张新表后重新交叉。每张表在三种摘录顺序下各运行一次。每批同时发送 16 个请求，时间按整批墙钟秒数计算。格式按 32 行固定位数核对，首位零计六位读数首位为零的项。',
        '用表|批次|先后|方式|整批用时|输出|格式通过|首位零|整份全对|逐行正确|单号正确|抢占|前缀命中',trials,
        '10 10 10 14 14 11 13 11 13 13 13 10 13','bound6lean · range.jsonl · sec 与 delta',None,3,'range235')
    book.data('首位配对','相同的输入仅改变六位上行量首位的取值范围',
        '原方式只限位数，新方式还要求每个上行量首位为 1 至 9。各表在新旧两种约束下按题目配对。逐行数汇总自“首位逐行”。差值为新减原。',
        '用表|表号|摘录顺序|原首位零|新首位零|原全对|新全对|原对项|新对项|差值|输入摘要',keyrows,
        '10 10 14 13 13 11 11 11 11 11 23','bound6lean · range.jsonl · 输入摘要与批次',None,3,'range235 rangeeffect235')
    book.data('首位逐行','核对读数的实际位数、首位和所在单号',
        '返回单号保留四位，读数保留六位，包括前导零。只计该位置单号及读数都正确的项。新表使用另一组固定随机种子，原行号从 1 开始。',
        '用表|表号|摘录顺序|目标次序|原行号|单号|正确值|原单号|原读数|新单号|新读数|原正确|新正确',items,
        '10 10 14 12 11 11 13 11 13 11 13 11 11','inventory/readingcards.json · bound6lean/newcards.json · range.jsonl',None,3,'range235')
