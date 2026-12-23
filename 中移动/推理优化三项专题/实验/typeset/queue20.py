from first20 import *
def check_batch(cases,it='j'):
    reference=None
    for test,v in cases.items():
        trace=[]
        for i,r in enumerate(v):
            assert r['rep']==i and abs(r['tps']*r['sec']-sumf(r['rows'],'n'))<.0001
            assert not hit(r)
            assert r['delta']['request_success_total']==len(r['rows'])
            trace.append([(x[it],x['q'],x['s'],x['n'],x['at'],x['category'])for x in r['rows']])
        if reference is None: reference=trace
        assert reference==trace
def collect(name,test,mode):
    return [r for r in selected(name,'admission')if r['test']==test and r['mode']==mode]
def queue20(d):
    add=d.add
    tts=['fifo6','prio6','fifo7','prio7']
    src='fifo6 fifo7 prio6 prio7 · admission · queues.py'
    tags=['6 号先到先服务','6 号优先级','7 号先到先服务','7 号优先级']
    modes={'barrier':'分批等待','continuous':'连续接纳'}
    pairings={(t,m):collect(t,'burst',m)for t in tts for m in modes}
    check_batch(pairings)
    get=lambda v:flat(fields(v,'rows'))
    table=[]
    for t,label in zip(tts,tags):
        q,r=(pairings[t,m]for m in modes)
        table.append([label,fmt(mf(q,'sec')),fmt(mf(r,'sec')),fmt(mf(q,'tps')),fmt(mf(r,'tps')),up(mf(q,'tps'),mf(r,'tps'))])
    add('continuous20','各组 16 条长短请求在两种接纳方式下的处理结果','19 11 11 11 11 11','设备及策略|分批时间|连续时间|分批吞吐|连续吞吐|增幅',table,src+' · burst')
    add('seen20','6 号设备按到达先后处理时用户等待时间的不同起点','13 12 13 12 12 12','接纳方式|提交延后|提交至首响|到达至首响|到达至结束|结束 P95',
        [[nm,fmt(mf(v,'queue_ms')),fmt(mf(v,'ttft')),fmt(mf(v,'first_ms')),fmt(med(dur)),fmt(q95(dur))]for m,nm in modes.items()for v in [get(pairings['fifo6',m])]for dur in [[(x['done']-x['at'])*1000 for x in v]]],src+' · fifo6 · burst')
    fig,axes=plt.subplots(1,2,figsize=(7.45,3.97),sharey=True)
    rec={}
    for ai,(m,nm)in enumerate(modes.items()):
        ax=axes[ai];frame(ax,'到达后的时间（s）','x')
        y=pairings['fifo6',m][0]['rows'];rec[nm]=[]
        for i,x in enumerate(y):
            a=x['submit'];b=x['first_ms']/1000;c=x['done']
            rec[nm].append([i+1,a,b,c])
            for left,right,color in [(0,a,'#D8DFE4'),(a,b,'#D17C40'),(b,c,T)]:
                ax.barh(i+1,right-left,.7,left=left,color=color)
        ax.set_title(nm,color=N,pad=7,size=10)
        ax.set_yticks(range(1,17));ax.set_ylim(16.95,.1);ax.set_xlim(0,22)
    axes[0].set_ylabel('请求编号')
    fig.legend([patches.Patch(fc=c)for c in ['#D8DFE4','#D17C40',T]],['尚未提交','已提交至首个 token','后续输出'],ncol=3,loc='upper center',bbox_to_anchor=(.51,1.09))
    writefig(d,'burst20',fig,'schedule',rec,src+' · fifo6 · rep=0 · burst')
    bench=[]
    exps={'decode':'长回答在前','prefill':'长输入在前'}
    for k,label in exps.items():
        allv={t:collect(t,k,'fcfs'if t.startswith('fifo')else'priority')for t in tts}
        check_batch(allv)
        for t,vals in allv.items():
            obj=dict(t=t,k=k,name=label,config='到达顺序'if t.startswith('fifo')else'优先级',samples=vals,**group(get(vals),lambda r:r['category']))
            bench.append(obj)
    add('arrive20','两组输入中四条紧急请求的到达时机与处理工作量','14 10 12 12 12 12','负载|请求数|普通输入|紧急到达|紧急输入|总输出',
        [[r['name'],len(a),sumf(normal,'s'),fmt(min(fields(urgent,'at'))*1000,0),sumf(urgent,'s'),sumf(a,'n')]for r in bench if r['t']=='fifo6'for a in [r['samples'][0]['rows']]for normal,urgent in [([x for x in a if x['category']==s]for s in ['normal','urgent'])]],src)
    def summary(xx):
        return [fmt(mf(xx,'first_ms')),fmt(q95(fields(xx,'first_ms'))),fmt(q95([(x['done']-x['at'])*1000 for x in xx]))]
    add('urgent20','普通与紧急请求混合到达时的等待和交付时间','13 10 10 10 11 10 10 11','负载|方式|急首响|急首 P95|急完 P95|普首响|普首 P95|普完 P95',
       [[r['name'],r['config'],*summary(r['urgent']),*summary(r['normal'])]for r in bench if r['t'].endswith('6')],src+' · fifo6 prio6')
    add('reorder20','两张卡倒置启动顺序后紧急请求首次响应和整批吞吐','12 7 10 10 11 11 10 9','负载|设备|原等待|新等待|等待降幅|原吞吐|新吞吐|抢占',
        [[a['name'],a['t'][-1],fmt(t0),fmt(t1),pct(1-t1/t0),fmt(mf(a['samples'],'tps')),fmt(mf(b['samples'],'tps')),int(delta(b['samples'],'num_preemptions_total'))]for a,b in zip(bench[::2],bench[1::2])for t0,t1 in [(mf(a['urgent'],'first_ms'),mf(b['urgent'],'first_ms'))]],src+' · decode prefill')
    plot(d,'ordinary20',['长回答组 · 紧急','长回答组 · 普通','长输入组 · 紧急','长输入组 · 普通'],{name:[q95(fields(r[k],'first_ms'))/1000 for r in bench if r['t']==t for k in ['urgent','normal']]for name,t in [('先到先服务','fifo6'),('紧急请求优先','prio6')]},'首次响应 P95（s）',src,'bar',2.63,fmtvalue=2)
    assert all(len(r['samples'])==5 for r in bench)
def shares20(d):
    for tab,t,f,labels,title in [
        ('quota20','fair15','quota',{'fifo':'按到达顺序','urgent':'入口严格优先','engine':'引擎优先级','quota':'连续三条让位'},'短请求连续进入时不同处理方式下的首次响应'),
        ('shares20','shares15','shares',{'q3':'3 条','q7':'7 条','q11':'11 条','urgent':'不限条数'},'保持四个在途位置时改变短请求连续入场数的复测')]:
        x=group(selected(t,f),lambda v:v['mode'])
        check_batch(x,'i')
        assert all(len(a)==(8 if f=='quota'else 5)for a in x.values())
        src=f'{t} · {f}.jsonl · {f}.py'
        def first(k,m):
            return [r['first_ms']/1000 for r in flat(fields(x[k],'rows'))if r['category']==m]
        def lower(k):
            return [(q['i'],q['first_ms']/1000)for r in x[k]for q in r['rows']if q['category']=='normal'and q['i']>=4]
        d.add(tab,title,'15 10 11 11 11 11 10','方式|急中位|急 P95|普中位|普 P95|后四条中位|总吞吐',
          [[nm,fmt(med(q)),fmt(q95(q)),fmt(med(u)),fmt(q95(u)),fmt(med([r[1]for r in lower(k)])),fmt(mf(x[k],'tps'))]for k,nm in labels.items()for q,u in [(first(k,'urgent'),first(k,'normal'))]],src)
        if tab=='shares20':
            plot(d,'quotafig20',list(labels.values()),{'紧急请求':[q95(first(k,'urgent'))for k in labels],'普通请求':[q95(first(k,'normal'))for k in labels]},'到达至首个 token 的 P95（s）',src,'line',2.42,xlabel='普通请求排队时连续放行紧急请求的数量')
