from first20 import *
def session20(d):
    add=d.add
    tt=['noc14','long14','kc14']
    x=matched(tt,'search')
    check=lambda v: [(i['seed'],i['lines'],i['session'],i['turn'],i['gold'],i['q'])for i in v]
    for v in x:
        assert check(v)==check(x[0])and len(v)==sumf(v,'hit')==80
    gg=[group(u,lambda r:r['lines'])for u in x];ns=list(gg[0])
    src='noc14 long14 kc14 · search · sessions.py'
    add('seek20','查询、修改和恢复版本时三种服务在相同问题上的累计用时','9 12 10 10 10 12 12','行数|输入中位|关闭复用|原配置|四位|原复用量|四位复用量',
        [[n,int(mf(gg[0][n],'s'))if mf(gg[0][n],'s')%1==0 else fmt(mf(gg[0][n],'s'),1),*[fmt(sumf(q[n],'elapsed'))for q in gg],*[int(delta(q[n],'prefix_cache_hits_total')) for q in gg[1:]]]for n in ns],src)
    turns=['查询前部','查询中部','查询尾部','修改后','恢复后']
    plot(d,'seektime20',turns,{nm:[mf([z for z in p[1800]if z['turn']==i],'elapsed')for i in range(5)]for nm,p in zip(['关闭复用','未压缩','四位'],gg)},'请求耗时（s）',src,'bar',2.51)
    y=matched(['lb14','lk14'],'far'); assert check(y[0])==check(y[1])
    for g in y:
        assert len(g)==60 and all(v['n']==7 and v['hit']==(v['answer']==v['gold'])for v in g)
    layers=[group(z,lambda r:r['lines'])for z in y]
    sz=list(layers[0]);src='lb14 lk14 · far · far.py · sessions.bill'
    add('far20','放宽至 131072 个 token 后同一批工单问题的处理结果','10 12 7 10 10 12 12','行数|输入中位|题数|原答对|四位答对|原用时|四位用时',
       [[n,mf(a,'s'),len(a),sumf(a,'hit'),sumf(b,'hit'),fmt(sumf(a,'elapsed')),fmt(sumf(b,'elapsed'))]for n in sz for a,b in [(layers[0][n],layers[1][n])]],src)
    c,v=layers[0][7300],layers[1][7300]
    heat(d,'where20',[k+q for k in ['原配置 · ','四位 · ']for q in ['会话一','会话二','会话三']],turns,[[int(j['hit'])for j in vec if j['session']==n]for vec in [c,v]for n in range(3)],src,0,'',height=2.54,formatter=lambda x:'正确' if x else'错误')
    def bins(a):
        return [(r['session'],r['turn'])for r in a]
    assert bins(c)==bins(v)
    add('history20','同一份 7300 行资料在五个连续问题中的前缀响应','14 10 12 12 11 10 10','操作|共享长度|原命中|四位命中|原耗时|原答对|四位答对',
        [[nm,mf(p,'shared'),int(med(map(hit,p))),int(med(map(hit,q))),fmt(mf(p,'elapsed')),sumf(p,'hit'),sumf(q,'hit')]for i,nm in enumerate(turns)for p,q in [tuple([j for j in s if j['turn']==i]for s in (c,v))]],src)
    src='clip15 · windows998 · windows4942 · versions.py · lb14/far'
    groups=[];short=[]
    for seed in [998,4942]:
        vals=rows('clip15','windows'+str(seed));a=group(vals,lambda r:r['mode'])
        for mode,items in a.items():
            if seed==998:assert fields(items,'root')==fields(c,'q')and fields(items,'gold')==fields(c,'gold')
            assert len(items)==15 and sumf(items,'n')==105
            groups.append([seed,dict(stale='会话和编号',version='带版本窗口',tail='原文加窗口')[mode],sumf(items,'hit'),sumf(items,'s'),mf(items,'s'),fmt(sumf(items,'prep'),3),fmt(sumf(items,'total'))])
        for j,(u,w)in enumerate(zip(a['stale'],a['version'],strict=True)):
            assert u['root']==w['root'] and w['hit'] and u['hit']==(u['turn']!=3)
            if seed==998 and u['sid']==0:
                short.append([turns[j],w['snapshot'][:6],w['gold'],u['answer'],w['answer'],'复用'if u['stale']else'写入','复用'if w['version']else'写入'])
    add('ticket20','同一工单修改和恢复时两种查找方式返回的实际处理码','12 10 10 10 11 9 10','操作|版本摘要|应答|无版本|带版本|无版本键|版本键',short,src+' · 998 · 0')
    add('clip20','两组独立工单记录在三种资料组织方式下的结果','8 15 9 12 11 10 11','种子|送入内容|答对|总输入|输入中位|准备耗时|总耗时',groups,src)
    flow(d,'evidence20',[
        ['读取范围','按会话定位资料\n核对当前版本','查找指定工单\n检查是否唯一','取前后各 8 行'],
        ['版本命中','比较工单号与版本\n核对会话范围','同版本取已有窗口\n变更后重新构造','生成并评分'],
        ['恢复旧版','核对恢复后的摘要\n和有效业务版本','读取对应的旧窗口\n或从原文重建','核对恢复的值']
    ],src)
def lang20(d):
    add=d.add
    tt=['read14','readk14']
    names={'cn_lookup_all':'完整资料','cn_lookup_three':'三个候选','cn_qa_all':'中文问答'}
    src='read14 readk14 · cn_lookup_all · cn_lookup_three · cn_qa_all · chinese.py'
    panels={}
    for k in names:
        orig=None
        for t in tt:
            x=rows(t,k);y=flat(fields(x,'rows'))
            assert len(x)==50 and fields(y,'i')==list(range(200))
            if orig:assert fields(orig,'q')==fields(y,'q')
            else:orig=y
            panels[t,k]=(x,y)
    add('read20','LongBench 两个中文任务在不同输入组织与 KV Cache 下的实测','10 14 11 10 9 11 11','配置|输入方式|总输入|总输出|精确命中|字符 F1|总用时',
      [[nm,names[k],sumf(z,'s'),sumf(z,'n'),sumf(z,'hit'),pct(avg(fields(z,'f1')))if k=='cn_qa_all'else'—',fmt(sumf(x,'wall'))]for k in names for nm,t in zip(['未压缩','四位'],tt)for x,z in [panels[t,k]]],src)
    curr=panels['read14','cn_lookup_three'][1]
    assert fields(curr,'id')==fields(panels['read14','cn_lookup_all'][1],'id')
    r=[x for x in curr if not x['hit']]
    add('notfound20','中文段落定位只取前三个候选时漏掉的原段落','10 10 17 11 11 11','样本序号|原编号|送入的三段|真实排名|原回答|四位回答',
        [[a['i']+1,a['gold'],'、'.join(map(str,sorted(a['order'][:3]))),a['order'].index(a['gold'])+1,a['pred'],panels['readk14','cn_lookup_three'][1][a['i']]['pred']]for a in r],src)
    v,z=[panels[t,'cn_qa_all'][1]for t in tt]
    print('qa',collections.Counter((x['hit'],y['hit'])for x,y in zip(v,z)),sum(x['a']==y['a']for x,y in zip(v,z)))
    plot(d,'passages20',['完整资料','三个候选'],{nm:[sumf(panels[t,k][0],'wall')for k in list(names)[:2]]for t,nm in zip(tt,['未压缩','四位'])},'200 题累计用时（s）',src,'bar',2.39,fmtvalue=2)
def gate20(d):
    src='choice4/language_zh · choice5/language_en · route_read.py'
    tabs=[];extra=[];stat=[]
    for tag,code,nm in [('choice4','zh','中文'),('choice5','en','英文')]:
        recs=rows(tag,'language_'+code)
        assert len(recs)==150
        x=group(recs,lambda r:r['mode'])
        v={k:flat(fields(z,'rows'))for k,z in x.items()}
        for k,r in v.items():
            assert len(x[k])==50 and fields(r,'i')==list(range(200))
            assert fields(r,'id')==fields(v['all'],'id')
            assert fields(r,'gold')==fields(v['all'],'gold')
            assert not delta(x[k],'prefix_cache_hits_total')
            assert all(s['hit']==(s['gold']==s['pred'])for s in r)
        for i,(z,t,g) in enumerate(zip(v['all'],v['three'],v['gate'])):
            assert g['eligible']==(g['margin']>=1.65 and g['matched']>=12 and g['coverage']>=.18)
            assert g['q']==(t if g['eligible']else z)['q']
        for k,n in [('all','全部输入'),('three','固定三段'),('gate','按分数选择')]:
            a=v[k];short=sum(int(k=='three'or k=='gate'and r['eligible'])for r in a)
            tabs.append([nm,n,short,200-short,sumf(a,'s'),sumf(a,'n'),sumf(a,'hit'),fmt(sumf(x[k],'wall'))])
        for m in [True,False]:
            ii=[r['i']for r in v['gate']if r['eligible']==m]
            g=[v['gate'][j]for j in ii]
            extra.append([nm,('用三段' if m else '回到全文'),len(g),sum(u['gold']not in u['sort'][:3]for u in g),*[sum(v[k][i]['hit']for i in ii)for k in ('all','three','gate')]])
        for z in v['gate']:
            if not v['three'][z['i']]['hit']:
                stat.append([nm,z['i']+1,z['matched'],pct(z['coverage']),fmt(z['margin']),z['sort'].index(z['gold'])+1,'三段' if z['eligible']else '全文','正确' if z['hit']else'有误'])
    d.add('route20','在中英文段落定位中根据匹配情况决定是否保留原文','8 14 9 9 11 10 9 10','任务|输入选择|三段数|全文数|总输入|总输出|命中|总用时',tabs,src)
    d.add('whichroute20','按资料是否缩减分组核对真实段落和回答','8 14 9 11 11 11 11','任务|判定|题数|前三缺失|全文命中|三段命中|选择后命中',extra,src)
    print('Missed lookup',stat[:16])
    d.add('whygate20','中文三段输入漏掉的四道题在选择资料时的实测分数','8 9 10 11 11 10 9 9','任务|序号|匹配数|覆盖比例|首二比值|实际排名|送入|回答',[s for s in stat if s[0]=='中文'],src)
