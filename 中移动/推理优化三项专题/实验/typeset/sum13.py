from third13 import *
from finalmetrics import condition,labels
def spread13(d):
    add=d.add
    plans=[('四组 TP2',['p2x4a1','p2x6a2','p2x8a1','p2x10a1']),('两组 TP4',['nat4x4','nat4x8']),('一组 TP8',['nat8x4'])]
    cells=[]
    for label,tags in plans:
        p=[jo(RAW/'inventory'/(t+'_check.json'))for t in tags]
        assert sumf(p,'ok')==384 and sumf(p,'fail')==0
        cells.append([label,len(tags),p[0]['ok'],sumf(p,'ok'),sumf(p,'pair_dup'),sumf(p,'wrong_count'),sumf(p,'missing_bytes')//2**20])
    add('layout13','八张卡按三种方式分组后逐卡读取 Q、K、V 分片的核对结果','14 7 11 10 11 11 10',
        '布局|组数|每组项数|匹配项数|相邻重复|等分错误|少读容量',cells,'inventory/*_check.json · p2x4a1 p2x6a2 p2x8a1 p2x10a1 nat4x4 nat4x8 nat8x4 · layoutcheck.py')
    tags=['nat8x','nat4x','p2x']
    caps=[1,4,8,16,32];sr='routes/nat8x_steady · nat4x_steady · p2x_steady'
    for b in caps:
        r=[route(t,'steady',b=b)for t in tags];reqcheck(r)
        for paths in r:
            for x in paths:
                assert sorted(flat(x['devices'].values()))==list(range(4,12))
    def rate(t,b):return mf(route(t,'steady',b=b),'tps')
    data=[[b,*[fmt(rate(t,b))for t in tags],*[signedpct(rate(t,b)/rate(tags[0],b)-1)for t in tags[1:]]]for b in caps]
    add('spread13','不启用预测时相同八卡按三种并行方式分组的结果','8 12 12 12 13 13','并发|一组 TP8|两组 TP4|四组 TP2|两组增幅|四组增幅',data,sr)
    plot(d,'spreadd13',[str(n)for n in caps],{lab:[fmtval for fmtval in [q95(fields(flat(fields(route(t,'steady',b=b),'rows')),'ttft')) for b in caps]]for t,lab in zip(tags,['一组 TP8','两组 TP4','四组 TP2'])},'请求 TTFT 的 P95（ms）',sr,'line',2.58,xlabel='同时在途的请求上限')
def last13(d):
    add=d.add
    evsrc='ev23 evs23 · slices · steps_0 · steps_1 · timeworker.py'
    a,b=(rows(t,'slices')for t in ('ev23','evs23'))
    assert [(x['q'],x['kind'],x['s'],x['n'])for x in a]==[(x['q'],x['kind'],512,192)for x in b]
    table=[];sp=[]
    for nm,t in [('原版','ev23'),('合用','evs23')]:
        for rank in (0,1):
            x=rows(t,'steps_'+str(rank))
            assert len(x)==384 and fields(x,'step')==list(range(5,29))*16
            table.append([nm,rank,len(x),*[fmt(mf(x,k+'_ms'),3)for k in ('model','sample')],fmt(mf(x,'draft_ms'),3)if t=='evs23'else'—',fmt(mf(x,'entire_ms'),3),fmt(q95(fields(x,'entire_ms')),3)])
            if rank==0:sp.append(x)
    add('evsteps13','双卡在相同生成位置采集的单次迭代设备耗时','10 7 9 10 10 10 10 10','设置|进程|迭代数|主计算|采样段|其中起草|完整迭代|迭代 P95',table,evsrc)
    tr=[]
    for k,nm in [('report','巡检报告'),('code','代码生成'),('copy','逐行复制'),('math','数值分析'),('json','结构化输出')]:
        aa,bb=([q for q in x if q['kind']==k]for x in [a,b])
        z=acceptance([dict(delta=q['diff'])for q in bb])
        tr.append([nm,len(aa),z['steps'],z['yes'],fmt(z['per']),fmt(mf(aa,'tpot')),fmt(mf(bb,'tpot')),fmt(mf(bb,'e2e'))])
    add('uptake13','固定输出 192 个 token 时不同输入的候选采纳与服务表现','12 6 10 9 9 10 10 10','输入|条数|起草轮数|采纳数|每轮采纳|原 TPOT|新 TPOT|新总时延',tr,evsrc)
    for t,ar,ag in [('ev23',516,4),('evs67',540,20)]:
        kv=json.load(gzip.open(RAW/t/'kernels.json.gz'))
        assert [sum(k in y['name'].lower()for y in kv)for k in ('allreduce','allgather')]==[ar,ag]
    ts=['t_b67v','t_k1','t_k2','t_k3']
    for t in ts:pair(ts[0],t)
    add('width13','不合并投影时双卡服务改变预测步数的实际结果','10 10 10 10 11 11 11','并发|输入|输出|原版|一步|两步|三步',[[*p['key'][:3],*[fmt(speed(t,i))for t in ts]]for i,p in enumerate(pair(ts[0],ts[1]))],' '.join(ts)+' · regular')
    arms=[('t_b45','t_join45','regular'),('tb67b','tj67b','rep_b'),('tb67b','tj67b','rep_c'),('q_ref','q_join8','regular'),('qb8b','qj8b','rep_b'),('qb8b','qj8b','rep_c'),('oct4','octm4','regular'),('ob4b','oj4b','rep_b'),('ob4b','oj4b','rep_c')]
    src=' · '.join(' '.join(t)for t in arms)
    jobs=[]
    for i,(u,v,k) in enumerate(arms):
        assert tag(u)['cards']==tag(v)['cards']
        for j in range(len(tag(v)['cards'])):
            x=jo(RAW/v/f'pair_{j}.json')
            assert x['align']==128 and all(q['status']=='pair' for q in x['records'])
        jobs.append(pair(u,v,k))
    pg=jobs[3];oc=jobs[6]
    add('wide13','同一组设备内不开启和开启投影合并与两步预测的输出吞吐','11 6 9 9 10 9 9 10','输入 / 输出|并发|原四卡|新四卡|四卡增幅|原八卡|新八卡|八卡增幅',
        [[condition(x),x['key'][0],*flat([fmt(y['a']),fmt(y['b']),signedpct(y['gain'])]for y in (x,v))]for x,v in zip(pg,oc)],src)
    arr=np.array([[y['gain'] for y in ww] for ww in jobs])
    allg=np.array([[y['rep'] for y in ww]for ww in jobs])
    assert arr.shape==(9,6)and allg.shape==(9,6,5)
    fig,ax=plt.subplots(figsize=(7.28,2.77));frame(ax,'双卡、四卡与八卡吞吐增幅（%）')
    for j,(i,label)in enumerate([(0,'双卡'),(3,'四卡'),(6,'八卡')]):
        ax.plot(np.arange(6),arr[i]*100,label=label,color=COL[j],marker='osD'[j],ms=5)
    ax.axhline(20,color=FALL,ls=(0,(4,2)),label='20% 目标',lw=1.3)
    ax.set_xticks(np.arange(6),labels);ax.set_xlim(-.32,5.32);ax.set_ylim(0,99)
    legend(ax,[1,2,3,4]);writefig(d,'cardgain13',fig,'trace',{'双卡':list(arr[0]),'四卡':list(arr[3]),'八卡':list(arr[6])},src)
    add('rerun13','九组对照中每组六种负载的增幅分布','8 9 11 11 11 12 12','卡数|输入组|先启动|最低中位|最高中位|最小单批|达标批数',
        [[len(tag(u)['cards']),['一','二','三'][idx%3],'原版'if tag(u)['ts']<tag(v)['ts']else'合用',pct(min(arr[idx])),pct(max(arr[idx])),pct(allg[idx].min()),f"{(allg[idx]>=.2).sum()} / 30"]for idx,(u,v,k)in enumerate(arms)],src)
    assert (allg>=.2).sum()==267 and (arr>=.2).sum()==54
    res=[]
    for z,i,j in zip(*np.where(allg<.2)):
        u,v,k=arms[z];p,q=(batch(t,i,k)[j]for t in (u,v))
        res.append([len(tag(u)['cards']),j+1,fmt(p['tps']),fmt(q['tps']),fmt(p['rows'][0]['ttft']),fmt(q['rows'][0]['ttft']),pct(allg[z,i,j])])
    add('low13','单路输入 2048 个 token 时三批低于目标的记录','8 8 10 10 11 11 10','卡数|批次|原吞吐|新吞吐|原 TTFT|新 TTFT|增幅',res,src+' · rep_b')
    soal=selected('oj4b','soak')
    assert len(soal)==128 and all(z['errors']==0 and z['b']==len(z['rows']) and all(q['n']==z['n']for q in z['rows'])and z['delta']['request_success_total']==z['b'] for z in soal)
    add('again13','四卡和八卡更改配置前后的逐题判定及输出一致性','15 9 9 9 9 9 10 10','卡数及题集|题数|原版正确|合用正确|由对转错|由错转对|答案相同|全文相同',[[lab+nm,v['total'],v['a'],v['b'],v['lost'],v['fixed'],v['equal_pred'],v['same']]for lab,s,w in [('四卡 ','q_ref','q_join8'),('八卡 ','ob4b','oj4b')]for nm,ds in [('C-Eval','ceval'),('GSM8K','gsm')]for v in [shift(s,w,ds)]],'q_ref q_join8 ob4b oj4b · ceval · gsm')
    add('steady13','三种卡数下持续轮换八种输入组合的完成情况','8 8 10 10 10 10 10 12','卡数|批数|请求数|输出量|异常数|抢占数|总耗时|合计吞吐',
        [[len(tag(t)['cards']),len(x),sumf(x,'b'),n,sumf(x,'errors'),int(delta(x,'num_preemptions_total')),fmt(sumf(x,'sec')),fmt(n/sumf(x,'sec'))]for t in ('tj67b','qj8b','oj4b')for x in [selected(t,'soak')]for n in [sum(y['b']*y['n']for y in x)]],'tj67b qj8b oj4b · soak')
def cap13(d):
    base='max8x4'
    row=[('一组 TP8','nat8x'),('一组 TP8',base),('两组 TP4','nat4x'),('四组 TP2','p2x')]
    r=[route(t,'steady',b=32)for _,t in row];reqcheck(r)
    cells=[]
    for (name,t),g in zip(row,r):
        cap=[int(config(n)[config(n).index('--max-num-seqs')+1])for n in g[0]['servers']]
        assert len(set(cap))==1 and sorted(flat(g[0]['devices'].values()))==list(range(4,12))
        allr=flat(fields(g,'rows'))
        cells.append([name,cap[0],sum(cap),fmt(q95(fields(allr,'ttft'))),fmt(mf(g,'sec'),3),fmt(mf(g,'tps')),signedpct(mf(g,'tps')/mf(r[1],'tps')-1)])
    d.add('cap13','同时提交 32 条请求时调整单实例序列上限的对照','12 9 9 12 10 11 11','布局|每组上限|总上限|TTFT P95|整批耗时|总吞吐|增幅',cells,'routes/nat8x_steady · routes/max8x4_steady · nat4x_steady · p2x_steady')
def observe13(d):
    sr='dex7 ex2a ex2b · mapping/permutation2.json · mapping/exchange.jsonl · exchange.py'
    x=rows('mapping','exchange');assert len(x)==3120
    for u,v in zip(rows('dex7','routing'),rows('ex2a','routing'),strict=True):
        assert u['q']==v['q'] and u['record']==v['record']
    assert sumf(x,'answer')==26*52
    def summary(k,f):
        v=[i for i in x if i['phase']=='prefill'and f(i['layer'])]
        n=sumf(v,'n');exact=sumf(v,'ordered');equal=sumf(v,'equal')
        return [k,n,exact,equal-exact,n-equal,pct(equal/n)]
    d.add('expair13','重排前后按原编号比较同一输入位置选中的六个专家','14 10 12 11 11 12','稀疏层|比较次数|次序相同|仅换序|成员有变|集合相同',
      [summary('第 1 层',lambda l:l==1),summary('第 2 至 8 层',lambda l:2<=l<=8),summary('第 9 至 16 层',lambda l:9<=l<=16),summary('第 17 至 26 层',lambda l:17<=l<=26),summary('全部 26 层',lambda l:True)],sr)
def partial13(d):
    src='ept23a ept23b ept23c · regular · group · ceval · gsm · mapping/selectedok.json'
    tags=['ept23a','ept23b','ept23c']
    assert jo(RAW/'mapping/selectedok.json')['total']==5291
    for t in tags:
        for k in ['regular','group']:pair(tags[0],t,k)
        assert tag(t)['cards']==[2,3]
    d.add('selreal13','第二组双卡使用三种专家顺序时的输出吞吐与完整题集得分','14 10 10 10 11 11 11','布局|单路|四路|八路|代码十六路|选择题对|数学题对',
        [[label,*[fmt(speed(t,i))for i in [0,3,4]],fmt(speed(t,4,'group')),score(t,'ceval')['hit'],score(t,'gsm')['hit']]for t,label in zip(tags,['原顺序','全部重排','调整 15 层'])],src)
    d.add('selpair13','结合原始专家顺序检查重排后逐题判分的变化','14 11 9 11 11 11 11','调整范围|题集|题数|由对转错|由错转对|答案相同|全文相同',
         [[label,nm,r['total'],r['lost'],r['fixed'],r['equal_pred'],r['same']]for t,label in zip(tags[1:],['全部重排','调整 15 层'])for nm,ds in [('C-Eval','ceval'),('GSM8K','gsm')]for r in [shift(tags[0],t,ds)]],src)
