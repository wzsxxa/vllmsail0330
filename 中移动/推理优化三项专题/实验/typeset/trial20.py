"""Paired desktop comparisons. Cluster repeated attempts by task ID before resampling."""
from pilot20 import *
def getpairs(base,x='_ref',y='_opt'):
    v=cohort(base+x,base+y)
    assert len({z['id']for z,_ in v})==len(v)
    assert all(not u['score']or u['status']!='unsupported'for u in flat(v))
    return v
def partition(z):
    a,b=zip(*z)
    k=len(keep(z))
    r=sumf(a,'score');t=sumf(b,'score')
    return [len(z),r,t,k,r-k,t-k,len(z)-r-t+k]
def times(z):
    v=keep(z);a,b=zip(*v)
    k=measures(v)
    return [len(v),fmt(k['a']),fmt(k['b']),pct(k['speed']),sum(x['total_s']>y['total_s']for x,y in v),sum(x['total_s']>=2*y['total_s']for x,y in v)]
def strip(v):
    t=sumf(v,'total_s');m,i,e=[sumf(v,k)for k in ('model_s','img_s','exec_s')]
    assert t>=m+i+e
    return [m,i,e,t-m-i-e,t]
def countfull(v,t):
    return sum(sumf(v,name)for name in ('total_s','init_s','judge_sec')[:t])
def totalrate(v,t):
    return 3600*sumf(v,'score')/countfull(v,t)
def gaprow(z,t):
    x,y=zip(*z)
    a,b=zip(*keep(z))
    p,q=countfull(a,t),countfull(b,t)
    c,d=totalrate(x,t),totalrate(y,t)
    return [fmt(p),fmt(q),pct(p/q-1),fmt(c,1),fmt(d,1),pct(d/c-1)]
def constant(sets):
    same=set.intersection(*({i['id']for i,j in keep(z)}for z in sets))
    return [(i,j) for z in sets for i,j in z if i['id']in same]
def samples(v,t=1,num=50000,seed=810):
    clusters=group(v,lambda r:r[0]['id'])
    a=[]
    for z in clusters.values():
        x,y=zip(*z);common=keep(z)
        if common:
            b,c=zip(*common);p,q=countfull(b,t),countfull(c,t)
        else:p=q=0
        assert all(l['id']==r['id']for l,r in z)
        a.append([p,q,len(z),sumf(y,'score')-sumf(x,'score'),sumf(x,'score'),sumf(y,'score'),countfull(x,t),countfull(y,t)])
    a=np.array(a)
    rng=np.random.default_rng(seed)
    chunks=[]
    for i in range(0,num,1000):
        idx=rng.integers(len(a),size=(min(1000,num-i),len(a)))
        chunks.append(a[idx].sum(axis=1))
    p,q,n,r,c,d,u,w=np.concatenate(chunks,axis=0).T
    ok=(q>0)&(c>0)
    def summary(x):return [float(z)for z in np.quantile(x,[.025,.5,.975])]
    return dict(n=len(a),trials=num,valid=int(sum(ok)),speed=summary(p[ok]/q[ok]-1),gap=summary(r/n),through=summary(d[ok]*u[ok]/c[ok]/w[ok]-1))
def tabci(z,t=1):
    ci=samples(z,t)
    assert ci['trials']==ci['valid']
    return [ci['n'],*[pct(ci[k][i])if k!='gap'else signed(ci[k][i]*100)for k in ('speed','gap','through')for i in (0,2)]]
def traceplot(d,k,v,src):
    v=keep(v)
    a=[x['total_s']for x,y in v];b=[y['total_s']for x,y in v]
    fig,ax=plt.subplots(figsize=(7.48,3.02))
    frame(ax,'调整后用时（s）');ax.set_xlabel('逐次执行用时（s）')
    up=max(max(a),max(b))*1.05;vv=np.linspace(0,up,30)
    ax.plot(vv,vv*.5,color=O,lw=1.4,ls=(0,(5,3)),label='耗时减半')
    ax.plot(vv,vv,color=L,lw=1.2,ls=(0,(2,3)),label='耗时相同')
    points={}
    for i,(app,nm)in enumerate(domain.items()):
        z=[[x['total_s'],y['total_s']]for x,y in v if x['domain']==app]
        if not z:continue
        points[nm]=z
        ax.scatter(*zip(*z),s=38,marker='osD'[i],color=COL[(0,1,3)[i]],alpha=.82,label=nm,linewidths=.45,edgecolor='white',zorder=3)
    ax.set_xlim(0,up);ax.set_ylim(0,max(b)*1.16);legend(ax,range(len(points)+2),len(points)+2)
    writefig(d,k,fig,'pairs',points,src)
def trial20(d):
    add=d.add
    src='visits/proof{A,B,C}_{ref,opt} · desktop/proof{A,B,C} · confirm.py · audit.py'
    groups=['proof'+k for k in 'ABC']
    trials=[getpairs(k)for k in groups];collect=flat(trials);selected=keep(collect)
    assert len(collect)==168
    fixed=constant(trials)
    all_sets=list(zip('ABC',trials))+[('合计',collect)]
    apps=[(nm,[p for p in collect if p[0]['domain']==k])for k,nm in list(domain.items())[:2]]
    add('panel20','交换先后及更换任务顺序后三轮逐题判定','10 9 10 10 10 11 11 11','轮次|尝试对|逐次通过|合并通过|共同通过|仅逐次通过|仅合并通过|均未通过',
        [[k,*partition(z)]for k,z in all_sets+apps],src)
    add('paired20','按轮次、应用及每轮都交付的文件分别计算用时','13 11 11 11 11 11 10','范围|共同通过|逐次用时|合并用时|速度增幅|用时缩短|至少减半',
        [[k,*times(z)]for k,z in all_sets+apps+[('每轮通过',fixed)]],src)
    traceplot(d,'fastpair20',collect,src)
    x,y=zip(*selected)
    g=[('逐次通过',x),('合并通过',y)]
    for c in [0,1]:
        g.append((['逐次其他','合并其他'][c],[z[c]for z in collect if not accept20(*z)]))
    add('mech20','在共同成功与其他任务上实际消耗的推理和操作次数','14 8 10 10 12 11 11 11','范围|任务数|请求数|动作数|输入量|输出量|解析失败|动作报错',
       [[nm,len(v),*[sumf(v,k)for k in ('rounds','nops','htoks','otoks')],bad(v),errors(v)]for nm,v in g],src)
    add('account20','把同一项工作的时间分解到模型请求、画面准备和文档编辑','15 13 12 12 12 12','范围|等待模型|处理画面|执行动作|其他时间|总用时',
       [[nm,*map(lambda n:fmt(n,3),strip(v))]for nm,v in g],src)
    zz=[strip(v)for _,v in g[:2]]
    plot(d,'clock20',['逐次执行','合并执行'],{lab:[v[i]for v in zz]for i,lab in enumerate(['等待模型','处理画面','执行动作','其他'])},'52 项次累计用时（s）',src,'stack',2.48)
    add('cases20','四项工作表修改出现相反判定时的动作与结果','14 14 13 12 13 13','任务编号|目标|逐次动作|逐次结果|合并动作|合并结果',
        [[uid,nm,u['nops'],'通过' if u['score']else'未通过',v['nops'],'通过' if v['score']else'未通过']for uid,nm in [('4172ea6e','填到期日'),('7e429b8d','查负责人'),('a9f325aa','清理文本'),('abed40dc','按序去重')]for u,v in trials[0]if u['id'].startswith(uid)],src+' · A · desktop/range_checks.json')
    add('failend20','三轮中每种终止状态的总数、通过数和用时','12 10 10 10 11 10 11','终止状态|逐次数|逐次通过|逐次用时|合并数|合并通过|合并用时',[
        [name,*flat([[len(v),sumf(v,'score'),fmt(sumf(v,'total_s'))]for arm in zip(*collect)for v in [[j for j in arm if j['status']==code]]])]
        for code,name in [('saved','主动保存'),('repeated','重复中止'),('unsupported','不支持'),('budget','预算耗尽'),(None,'合计')]if code is not None]+[
             ['合计',*flat([[len(v),sumf(v,'score'),fmt(sumf(v,'total_s'))]for v in zip(*collect)])]],src)
    add('limits20','从开始执行到完成评分逐步扩大计时范围的影响','16 10 10 11 11 11 11','计时范围|逐次用时|合并用时|配对增幅|逐次每时|合并每时|每时增幅',[
        [k,*gaprow(collect,i+1)] for i,k in enumerate(['只计执行','增加准备','再加评分'])],src)
    add('resample20','按原始任务整体抽样得到的三个指标的区间端点','11 8 11 11 11 11 11 11','范围|题数|速度下限|速度上限|通过差低|通过差高|每时下限|每时上限',
        [[nm,*tabci(z,t)]for nm,z,t in [('仅执行',collect,1),('含前后',collect,3)]],src+' · trial20.samples · 50000 · seed=810')
    eqsrc='visits/equal_{ref,one,six,big,free} · desktop/equal.json · equaldsg.py · equal.py'
    eq=[('原方式','ref'),('单动作','one'),('组合','six'),('原图组合','big'),('无约束','free')]
    add('equal20','统一每次输出预算和隔离方式后的五组完整重跑','12 8 9 10 10 10 9 10','执行方式|图宽|推理轮|解析失败|动作报错|总输出|通过数|总用时',[
        [name,v[0]['width'],sumf(v,'rounds'),bad(v),errors(v),sumf(v,'otoks'),sumf(v,'score'),fmt(sumf(v,'total_s'))]for name,k in eq for v in [visits('equal_'+k)]],eqsrc)
    ab=[('原方式','组合',0,2),('单动作','组合',1,2),('原图组合','组合',3,2),('无约束','组合',4,2)]
    add('vary20','改变一组条件后两种设置均能完成的实际文件数和用时','13 10 11 11 11 10 11','原设置|对照|共同通过|仅原通过|仅新通过|原用时|新用时',
        [[a,b,*partition(z)[3:6],*times(z)[1:3]]for a,b,i,j in ab for z in [getpairs('equal','_'+eq[i][1],'_'+eq[j][1])]],eqsrc)
    heat(d,'samefiles20',[nm for nm,_ in eq],[nm for nm,_ in eq],[[len(keep(cohort('equal_'+a,'equal_'+b)))for _,b in eq]for _,a in eq],eqsrc,0,'',height=2.55,lo=0,hi=22)
