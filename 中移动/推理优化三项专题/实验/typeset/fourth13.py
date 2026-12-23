from third13 import *
def live13(d):
    add=d.add
    keyA='plain14r';keyB='lean14'
    p=pair(keyA,keyB,'strong')
    pair(keyA,keyB,'group')
    assert jo(RAW/'lean14/pp_1.json')['skipped']==1 and jo(RAW/'lean14/pp_0.json')['skipped']==0
    add('clean13','前后两段各 32 层时去掉末段重复输入嵌入的结果','16 10 10 13 9 10','装载方法|首段|末段|KV Cache|单路|八路',
       [[nm,*map(fmt,mems(t)),runner(t)['size'],fmt(speed(t,0,'strong')),fmt(speed(t,1,'strong'))]for t,nm in [(keyA,'原有装载'),(keyB,'仅首段保留')]],'plain14r lean14 · strong · service.log · pp_*.json')
    data=[]
    for label,tag1,tag2 in [('移除重复矩阵',keyA,keyB),('保存本地分片','orig23a','local23a')]:
        for k,nm in [('ceval_screen','C-Eval'),('gsm_screen','GSM8K')]:
            a,b=(sorted(rows(t,k),key=lambda x:x['i'])for t in (tag1,tag2))
            assert [(x['q'],x['s'],x['i'],x['gold'])for x in a]==[(x['q'],x['s'],x['i'],x['gold'])for x in b]
            data.append([label,nm,len(a),sumf(a,'hit'),sumf(b,'hit'),sum(x['a']==y['a']for x,y in zip(a,b)),sum(x['pred']==y['pred']for x,y in zip(a,b))])
    src='orig23a local23a local23b orig23b make23 · test · service.log · runner.json · split/state2.json'
    add('alike13','两种实际装载改动前后的逐题答案和完整输出对照','15 10 7 9 9 10 11','更改项|题集|题数|原答对|新答对|全文相同|答案相同',data,'plain14r lean14 orig23a local23a · ceval_screen · gsm_screen')
    tags=['orig23a','local23a','local23b','orig23b']
    for t in tags:pair(tags[0],t,'test')
    check=jo(RAW/'split/state2.json')
    assert len(check['files'])==26
    add('reload13','原始分片与双卡专用分片的四次真实服务启动','7 14 10 10 10 9 9','次序|权重入口|rank 0|rank 1|就绪|单路|四路',
      [[i+1,'双卡分片'if t.startswith('local')else'原始分片',*[fmt(y[1],3)for y in ranklog(t).values()],fmt(tag(t)['ready']),*[fmt(v)for v in speeds(t,'test')]]for i,t in enumerate(tags)],src)
def fault13(d):
    add=d.add
    y=flat(rows('mlp','hold4_r'+str(i))for i in range(4));src='mlp/hold4_r*.jsonl · late.py'
    parts=[];heights=[];samples=[];factors=[];summary=[]
    for k,v in group(y,lambda r:r['pause']).items():
        a=list(group(v,lambda r:r['rep']).values());assert len(a)==20
        assert all(sorted(fields(z,'rank'))==list(range(4))for z in a)
        spans=[(max(fields(z,'end'))-min(fields(z,'start')))*1000 for z in a]
        gaps=[(max(fields(z,'enter'))-min(fields(z,'enter')))*1000 for z in a]
        assert not k or all(min(fields(z,'work'))<.1 for z in a)
        correct=[sum(max(z,key=lambda q:q[tag])['rank']==z[0]['target']for z in a)for tag in ('enter','comm','end')]
        parts.append([k,len(a),fmt(med(gaps),3),fmt(med(spans),3),*[n if k else '—' for n in correct]])
        heights.append([mf([x for x in v if x['rank']==x['target']or not k],'comm'),mf([x for x in v if x['rank']!=x['target']],'comm')])
        if k==5:
            z=a[0];begin=min(fields(z,'start'))
            summary=[[r['rank'],fmt((r['enter']-begin)*1000,3),fmt(r['comm'],3),fmt((r['end']-begin)*1000,3),'延迟 5 ms'if r['target']==r['rank']else'正常'] for r in z]
        samples.extend(spans);factors.extend([k]*len(a))
    add('late13','四卡轮换引入等待时三种定位方法命中的次数','9 7 11 11 11 10 10','延迟|轮次|进入时差|全组耗时|最晚进入|等待最长|最晚结束',parts,src)
    add('onefault13','一次在 rank 0 推迟 5 ms 的四卡归约记录','8 14 13 14 13','进程|进入时刻|操作耗时|结束时刻|实际设置',summary,src+' · pause=5 rep=0')
    plot(d,'wait13',['1 ms','5 ms','15 ms'],{'推迟提交的进程':[r[0]for r in heights[1:]],'已在等待的其他进程':[r[1]for r in heights[1:]]},'归约调用耗时（ms）',src,'bar',2.56,fmtvalue=3,xlabel='开始归约前人为加入的等待')
    e=rows('fault','switch');src='fault/switch.jsonl · recover.py · switcha switchb switchc'
    t=[x for x in e if x['event']=='batch'];q=flat(fields(t,'rows'))
    assert len(q)==128 and len(set(fields(q,'q')))==128 and sumf(q,'n')==12288
    assert sorted(fields(q,'job'))==list(range(128))
    assert len([x for x in q if x['error']])==1
    desc={'paired':'两个副本在线','stale':'旧地址仍在使用','single':'单个副本承载','restored':'恢复双副本'}
    add('recover13','两个双卡副本实际退出和恢复时的服务表现','17 8 9 11 12 11','阶段|批数|请求数|输出量|批次耗时|整组吞吐',
       [[desc[k],len(z),len(flat(fields(z,'rows'))),sumf(z,'n'),fmt(mf(z,'sec'),3),fmt(mf(z,'tps'))]for k,z in group(t,lambda x:x['condition']).items()],src)
    plot(d,'cutover13',[str(x['index']+1)for x in t],{'各批实际输出吞吐':fields(t,'tps')},'输出吞吐（token/s）',src,'line',2.41,xlabel='按时间排列的批次编号')
    add('refuse13','连接建立之前注入单个失效地址的多副本分流测试','12 8 10 10 11 11','布局|批数|连接失败|完整交付|每批输出|整批用时',
        [[nm,len(v),sum(len(r['faults'])for r in v),sum(len(r['rows'])for r in v),int(mf(v,'n')),fmt(mf(v,'sec'),3)]for nm,t in [('两组双卡','dp2'),('四组单卡','dp4')]for v in [route(t,'fail')]],'routes/dp2_fail · routes/dp4_fail · router.py')
    assert len(set(x['answer']for x in e if x['event']=='warm'))==1
