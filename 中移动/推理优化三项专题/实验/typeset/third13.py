from second13 import *
def numeric13(d):
    add=d.add
    src='mlp/order4 · mlp/order2 · precision.py'
    schemes={'b16_serial':'BF16 逐次','b16_full':'BF16 合并','b16_owner':'先汇总再广播','f32_full':'FP32 合并','f32_serial':'FP32 逐次'}
    sets={}
    for n in [2,4]:
        values=flat(jsons(p)for p in sorted((RAW/'mlp').glob(f'order{n}_r*')))
        for k,v in group(values,lambda x:x['mode']).items():
            items=[]
            for key,b in sorted(group(v,lambda x:(x['m'],x['rep'])).items()):
                assert sorted(fields(b,'rank'))==list(range(n))
                items.append(dict(m=key[0],rep=key[1],us=med(max(t)for t in zip(*fields(b,'times'),strict=True)),any=max(q['across'][0]for q in b)>0,
                     inter=max(q['across'][1]for q in b),ref=max(q['error'][1]for q in b),rounded=max(q['rounded'][1]for q in b)))
            assert len(items)==48;sets[n,k]=items
    add('order13','相同输入下独立归约的组内一致性和精度对照','15 10 10 12 11 11','方法|双卡相同|四卡相同|四卡间差异|对定序求和|对舍入结果',
        [[lab,*[f"{48-sumf(sets[n,k],'any')} / 48"for n in (2,4)],*[pct(max(fields(sets[4,k],q)),4)for q in ('inter','ref','rounded')]]for k,lab in schemes.items()],src)
    sizes=[1,8,32,128,512,1024]
    def val(k,m):return mf([x for x in sets[4,k]if x['m']==m],'us')
    add('price13','四卡改变求和方式后处理四组输入的设备时间','10 12 12 14 12 12','每组行数|BF16 逐次|BF16 合并|汇总再广播|FP32 合并|FP32 逐次',
        [[m,*[fmt(val(k,m))for k in schemes]]for m in sizes],src)
    heat(d,'rank13',['逐次 BF16','合并 BF16','汇总再广播','合并 FP32'],[str(n)for n in [1,2,4,8,16,24,32,64]],
       [[sum(x['any']for x in sets[4,k]if x['m']==n)for n in [1,2,4,8,16,24,32,64]]for k in list(schemes)[:4]],src,0,'',height=2.38)
def route(t,case,mode='rr',b=None):
    z=selected('routes',t+'_'+case)
    v=[r for r in z if r['mode']==mode and (b is None or r['cap']==b)]
    assert len(v)==5 and sorted(fields(v,'rep'))==list(range(5)),(t,case,mode,b,len(v))
    return sorted(v,key=lambda x:x['rep'])
def reqcheck(it):
    a=None
    for y in it:
        p=[[(x['q'],x['s'],x['n'],x['session'],x['turn'])for x in sorted(z['rows'],key=lambda x:x['request'])]for z in y]
        if a is None:a=p
        assert a==p
        for r in y:
            assert abs(r['tps']-sumf(r['rows'],'n')/r['sec'])<1e-6
            for sid,q in group(r['rows'],lambda x:x['session']).items():
                assert list(range(len(q)))==fields(q,'turn')
                assert all(x['done']<=v['begin'] for x,v in zip(q,q[1:]))
def route13(d):
    add=d.add
    caps=[1,4,8,16,32]
    cols=['tp4base','tp4','dp2','dp4']
    sr='routes/ · '+', '.join(cols)+' · router.py'
    for b in caps:reqcheck([route(t,'steady',b=b)for t in cols])
    def rate(t,b):return mf(route(t,'steady',b=b),'tps')
    add('serve413','固定四张卡时各副本布局的整组输出吞吐','9 13 12 13 13 12','并发|原版 TP4|预测 TP4|两组 TP2|四组单卡|两组相对一组',
        [[b,*[fmt(rate(t,b))for t in cols],signedpct(rate('dp2',b)/rate('tp4',b)-1)]for b in caps],sr+' · steady')
    plot(d,'serves13',[str(n)for n in caps],{label:[rate(t,n)for n in caps]for t,label in zip(cols[1:],['一组 TP4','两组 TP2','四组单卡'])},'总吞吐（token/s）',sr,'line',2.69,xlabel='同时在途的请求上限')
    add('tails13','四张卡启用两步预测时各副本组合的尾部时延','12 8 12 12 12 11','布局|并发|TTFT 中位|TTFT P95|完成 P95|整批用时',
       [[lab,c,fmt(mf(z,'ttft')),fmt(q95(fields(z,'ttft'))),fmt(q95(fields(z,'e2e'))),fmt(mf(v,'sec'),3)] for t,lab in zip(cols[1:],['一组 TP4','两组 TP2','四组单卡'])for c in (8,16,32)for v in [route(t,'steady',b=c)]for z in [flat(fields(v,'rows'))]],sr+' · steady')
    mode={'rr':'轮流','least':'请求数','cost':'预计工作量','sticky':'兼顾会话'}
    for case in ('mixed','skew','affinity'):
        paths=list(mode)if case=='affinity'else list(mode)[:-1]
        reqcheck([route(t,case,k)for t in cols for k in (paths if t.startswith('dp')else['rr'])])
    add('select13','请求长度混合与按固定顺序输入时的分流结果','12 14 10 10 10 11','副本|策略|随机顺序|固定顺序|随机 P95|固定 P95',
      [[lab,mode[k],*[fmt(mf(v,'tps'))for v in [a,b]],*[fmt(q95(fields(flat(fields(v,'rows')),'e2e')))for v in [a,b]]]
       for t,lab in [('dp2','两组 TP2'),('dp4','四组单卡')]for k in list(mode)[:3]for a,b in [(route(t,'mixed',k),route(t,'skew',k))]],sr+' · mixed · skew')
    flow(d,'alloc13',[
       ['请求入队','输入长度与输出上限\n所属会话及轮次','上轮已经完成\n本轮才可分配','得到可调度请求'],
       ['副本选择','排除已隔离的组\n读取在途工作量','比较待处理成本\n计入会话迁移代价','提交给目标副本'],
       ['结果交付','检查流是否完整\n记录请求结束时间','释放预计工作量\n登记会话最后位置','下轮请求可以入队']
       ],sr)
    def loads(t,k):
        v=route(t,'skew',k);n=len(v[0]['servers'])
        return [[sum(y['n']for y in x['rows']if y['target']==i)for i in range(n)]for x in v]
    plot(d,'pressurebygroup13',['副本一','副本二','副本三','副本四'],{mode[k]:[avg(x)for x in zip(*loads('dp4',k))]for k in list(mode)[:3]},'每批平均输出量（token）',sr+' · dp4_skew','bar',2.51)
    details=[]
    for t,lab in [('dp2','两组'),('dp4','四组')]:
        for k,name in mode.items():
            v=route(t,'affinity',k)
            a=flat(fields(v,'rows'));tot=flat(fields(v,'delta'));hit=sumf(tot,'prefix_cache_hits_total');qry=sumf(tot,'prefix_cache_queries_total')
            assert len(a)==160 and int(qry)==sumf(a,'s') and len([x for x in a if x['turn']])==120
            details.append([lab,name,sumf(a,'same_host'),int(hit),pct(hit/qry),fmt(mf(v,'sec')),fmt(mf(v,'tps'))])
    add('affinity13','八个会话各连续发起四轮请求时的前缀复用和总耗时','8 13 9 12 10 10 10','副本|策略|回原组|复用量|命中率|耗时|吞吐',details,sr+' · affinity')
    plot(d,'stay13',['第 1 轮','第 2 轮','第 3 轮','第 4 轮'],{lab:[mf([x for x in flat(fields(route('dp4','affinity',k),'rows'))if x['turn']==j],'ttft') for j in range(4)] for k,lab in mode.items()},'TTFT（ms）',sr+' · dp4_affinity','line',2.73)
def balance13(d):
    add=d.add
    raw=rows('mapping','balance');src='dex7/routing.jsonl · mapping/balance.jsonl · expertmap.py'
    # Independent reconstruction from the original per-token routes, including top-6 uniqueness.
    meta=rows('dex7','routing')
    codes=['report','code','math','json','copy'];types=['巡检报告','代码生成','数学计算','结构化输出','逐行复制']
    assert len(meta)==60
    freq=dict(np.load(RAW/'mapping/frequencies.npz'))
    for part,signal in [('train','calibration'),('test','test')]:
        for i,v in enumerate(r for r in meta if r['phase']==signal):
            x=np.load(RAW/'dex7'/(v['key']+'.npz'))['routes']
            assert hashlib.sha256(x.tobytes()).hexdigest()==v['record']
            assert x.shape==(640,26,6)and np.all(np.diff(np.sort(x.astype(int),axis=2),axis=2)>0)
            a=np.array([[np.bincount(s[:,k,:].ravel(),minlength=64)for k in range(26)]for s in [x[:512],x[512:]]])
            assert np.array_equal(a,freq[part][i])
    desc={'linear':'连续分配','cyclic':'轮流分配','greedy':'按频率分配'}
    def layer(t,m,j,s='test'):
        rows0=[v for v in raw if v['slots']==t and v['mode']==m and v['phase']==j and v['split']==s]
        assert len(rows0)==30
        a=np.array(fields(rows0,'counts'))
        assert a.shape==(30,26,t) and np.all(a.sum(2)==6*(512 if j=='prefill'else 128))
        p=a.max(2)/a.mean(2)-1;assert np.allclose(p.mean(1),fields(rows0,'avg'))
        return p
    phase=['prefill','decode']
    sums=[]
    for i,name in enumerate(types):
        idx=np.arange(i,30,5)
        sums.append([name,*[pct(layer(2,k,p)[idx].mean())for p in phase for k in ('linear','greedy')]])
    add('types13','两组专家在不同类型的留出请求上的平均负载偏差','15 12 12 12 12','请求类型|输入原顺序|输入重排后|生成原顺序|生成重排后',sums,src)
    add('rangesmoe13','不同专家分组数量下的平均偏差与较重层的偏差','8 13 12 12 11 11','组数|分配方法|输入均值|输入 P95|生成均值|生成 P95',
        [[t,name,*flat([[pct(v.mean()),pct(quant(v.ravel(),.95))]for v in (layer(t,k,p)for p in phase)])]for t in [2,4,8]for k,name in desc.items()],src)
    sample=layer(2,'linear','prefill');opt=layer(2,'greedy','prefill')
    plot(d,'depth13',[str(i+1)if i%2==0 or i==25 else ''for i in range(26)],{'连续分配':sample.mean(0)*100,'按频率分配':opt.mean(0)*100},'平均偏差（%）',src,'line',2.83,xlabel='稀疏层序号')
    plot(d,'dispatch13',['两组','四组','八组'],{label:[layer(n,k,p).mean()*100 for n in (2,4,8)]for label,k,p in [('输入原顺序','linear','prefill'),('输入重排','greedy','prefill'),('生成原顺序','linear','decode'),('生成重排','greedy','decode')]},'平均偏差（%）',src,'bar',2.93,ncol=2)
    a=freq['test'].sum(0);lists=[]
    for j,lab in enumerate(['Prefill','Decode']):
        f=a[j];assert np.all(f.sum(1)==(512 if not j else 128)*6*30)
        first=int(np.argmax(f.max(1)/f.mean(1)))
        for layerid in sorted(set([0,12,25,first])):
            x=f[layerid]
            lists.append([lab,layerid+1,int(np.argmin(x)),int(x.min()),int(np.argmax(x)),int(x.max()),fmt(x.max()/x.mean())])
    add('hot13','留出请求在代表性稀疏层中的专家选择次数','11 7 10 9 10 9 11','阶段|层号|最少编号|次数|最多编号|次数|最高比均值',lists,src)
    p=jo(RAW/'mapping/permutation2.json')
    assert len(p)==26 and all(sorted(x)==list(range(64))for x in p.values())
    rows1=[]
    for label,k in [('第一层','1'),('第十三层','13'),('第二十六层','26')]:
        r=p[k]
        rows1.append([label,*[r[j]for j in [0,1,2,3,31,32,62,63]]])
    add('repmoe13','双卡重排时八个原始专家编号对应的新编号','14 7 7 7 7 7 7 7 7','稀疏层|原 0|原 1|原 2|原 3|原 31|原 32|原 62|原 63',rows1,'mapping/permutation2.json · mapping/verified.json')
    tags=['dst45','dse45','epg45'];label=['普通 TP','原顺序 EP','重排 EP']
    p=pair(tags[0],tags[1]);q=pair(tags[1],tags[2])
    add('ep13','两张相同物理卡上三个稀疏模型部署方式的输出吞吐','13 7 11 11 11 11','输入 / 输出|并发|普通 TP|原顺序 EP|重排 EP|重排变化',
        [[condition(x),x['key'][0],fmt(x['a']),fmt(x['b']),fmt(y['b']),signedpct(y['gain'])]for x,y in zip(p,q)],'dst45 dse45 epg45 · regular')
    plot(d,'epgrp13',[str(n)for n in (1,2,4,8,16)],{name:speeds(t,'group')for name,t in zip(label,tags)},'整批吞吐（token/s）','dst45 dse45 epg45 · group','line',2.58,xlabel='代码任务并发量')
    results=[]
    for nm,key in [('C-Eval','ceval'),('GSM8K','gsm')]:
        z=[sorted(rows(t,key),key=lambda x:x['i'])for t in tags]
        assert all([(x['i'],x['q'],x['gold'])for x in a]==[(x['i'],x['q'],x['gold'])for x in z[0]]for a in z[1:])
        a,b=z[1:]
        results.append([nm,len(a),*[sumf(y,'hit')for y in z],sum(x['hit']and not y['hit']for x,y in zip(a,b)),sum(not x['hit']and y['hit']for x,y in zip(a,b)),sum(x['a']==y['a'] for x,y in zip(a,b))])
    add('eptest13','稀疏模型小样本答题及两种 EP 布局的逐题差异','10 7 8 9 8 8 8 9','题集|题数|TP 对|原 EP 对|重排对|对转错|错转对|全文相同',results,'dst45 dse45 epg45 · ceval · gsm')
    chosen=rows('mapping','select')
    add('selected13','同时检查两个阶段后保留的重排层及留出请求的负载偏差','8 10 10 10 12 12','组数|重排层数|输入均值|生成均值|输入变差数|生成变差数',
        [[r['slots'],len(r['enabled']),*map(pct,r['held']),*r['worse']]for r in chosen],'mapping/select.jsonl · selector.py')
