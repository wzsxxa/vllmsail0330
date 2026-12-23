from data import *
from plots import *
def exp(q):
    return f"{q['key'][0]} 路 {q['key'][1]} / {q['key'][2]}"
def condition(r):return f"{r['key'][1]} / {r['key'][2]}"
labels=['1 路\n128 / 128','1 路\n512 / 128','1 路\n2048 / 64','4 路\n128 / 128','8 路\n128 / 128','1 路\n128 / 512']
def joint(d,num,a,f,m,b,u,v,soak,precision=True):
    def k(label):return label+str(num)
    add=d.add
    name='单卡'if num==11 else '双卡'
    p=pair(a,b)
    items=[(a,'原版'),(f,'只合并投影'),(m,'只启用预测'),(b,'两项同时启用')]
    part=pair(a,f);single=pair(a,m)
    add(k('ablation'),name+'相同权重条件下投影合并与两步预测的分项结果','12 8 10 11 11 10 11','输入 / 输出|并发|原版|只合并投影|只启用预测|两项合用|合用增幅',
        [[condition(r),r['key'][0],fmt(r['a']),fmt(z['b']),fmt(q['b']),fmt(r['b']),signedpct(r['gain'])]for r,z,q in zip(p,part,single)],' '.join(t for t,text in items)+' · regular')
    add(k('latencies'),name+'服务的首个 token、后续 token 与整批完成时间','13 6 10 10 10 10 12 12','输入 / 输出|并发|原 TTFT|新 TTFT|原 TPOT|新 TPOT|原整批|新整批',
        [[condition(r),r['key'][0],*[fmt(r[y])for y in ('a_tt','b_tt','a_tp','b_tp','a_ms','b_ms')]]for r in p],f'{a} {b} · regular · 客户端记录')
    pp=[p,pair(u,v,'rep_b'),pair(u,v,'rep_c')]
    src=f'{a} {b} · regular · {u} {v} · rep_b · rep_c'
    allg=[]
    for i,case in enumerate(zip(*pp)):
        ratios=flat(fields(case,'rep'))
        z=case[0]
        assert len(ratios)==15
        allg.append(ratios)
    add(k('replay'),name+'更换巡检记录与启动顺序后的增幅复验','13 7 11 11 11 11 11','输入 / 输出|并发|第一组|第二组|第三组|最小单批|通过批数',
        [[condition(c[0]),c[0]['key'][0],*[pct(r['gain'])for r in c],signedpct(min(q)),f'{sum(r>=.2 for r in q)} / 15']for c,q in zip(zip(*pp),allg)],src)
    fig,ax=plt.subplots(figsize=(7.35,2.88));frame(ax,'逐批吞吐增幅（%）')
    for j,label in enumerate(['第一组','第二组','第三组']):
        cx=np.repeat(np.arange(6),5)+.17*(j-1)
        y=flat([[v*100 for v in u[j*5:(j+1)*5]]for u in allg])
        ax.scatter(cx+np.tile(np.linspace(-.043,.043,5),6),y,label=label,color=COL[j],s=24,alpha=.9,marker='osD'[j],edgecolor='white',lw=.55,zorder=3)
    ax.axhline(20,color=FALL,ls=(0,(4,2)),label='20% 目标',lw=1.3)
    ax.set_xticks(np.arange(6),labels);ax.set_xlim(-.5,5.5);ax.set_ylim(min(0,min(flat(allg))*110),max(flat(allg))*110)
    legend(ax,[1,2,3,4])
    writefig(d,k('repfig'),fig,'scatter',{lab:v for lab,v in zip(labels,allg)},src)
    for typ in ['ceval','gsm']:shift(a,b,typ)
    add(k('switch'),name+'综合配置与原版服务逐题对照','11 9 10 10 9 9 10 11','数据集|题数|原版正确|合用正确|由对转错|由错转对|答案相同|全文相同',
        [[label,z['total'],z['a'],z['b'],z['lost'],z['fixed'],z['equal_pred'],z['same']]for label,ds in [('C-Eval','ceval'),('GSM8K','gsm')]for z in [shift(a,b,ds)]],f'{a} {b} · ceval · gsm')
    x=selected(soak,'soak')
    for r in x:
        assert r['errors']==0 and r['b']==len(r['rows'])and all(q['n']==r['n']for q in r['rows'])
        assert r['delta']['request_success_total']==r['b']
    tagset=['巡检报告','代码生成','巡检报告','数值分析','巡检报告','工单续写','巡检报告','巡检报告']
    rounds=group(x,lambda r:r['idx'])
    assert len(rounds)==8 and all(len(y)==len(x)//8 for y in rounds.values())
    add(k('soaktb'),name+'连续混合请求各组的吞吐与尾部延迟','11 13 7 9 11 10 11 11','任务|输入 / 输出|并发|请求数|吞吐中位|吞吐 P5|TTFT P95|耗时 P95',
        [[tagset[i],f"{q['s']} / {q['n']}",q['b'],sumf(g,'b'),fmt(mf(g,'tps')),fmt(quant(fields(g,'tps'),.05)),fmt(q95(fields(rr,'ttft'))),fmt(q95(fields(rr,'e2e')))]for i,g in rounds.items()for q,rr in [(g[0],flat(fields(g,'rows')))]],f'{soak} · soak')
    ranges=list(range(1,1+len(x)//8))
    trace={f"{g[0]['b']} 路":[z['tps']for z in g]for i,g in rounds.items()if i in (0,4,2,7)}
    trace=dict(sorted(trace.items(),key=lambda x:int(x[0].split()[0])))
    fig,ax=plt.subplots(figsize=(7.55,2.69));frame(ax,'输出吞吐（token/s）')
    for i,(key,values)in enumerate(trace.items()):ax.plot(ranges,values,lw=1.45,color=COL[i],marker='osDv'[i],ms=3.6,label=key)
    ax.set_xlim(.4,max(ranges)+.6);ax.set_xlabel('轮次');ax.set_ylim(0,max(flat(trace.values()))*1.08)
    ax.xaxis.set_major_locator(MaxNLocator(10,integer=True));legend(ax,trace)
    writefig(d,k('soakfig'),fig,'trace',trace,f'{soak} · soak · 128 / 128')
    for key,value in dict(nw=len(x),nr=sumf(x,'b'),nt=sum(w['b']*w['n']for w in x),nround=len(x)//8,
                          preempt=int(delta(x,'num_preemptions_total')),secs=fmt(sumf(x,'sec')),pairs=sum(r>=.2 for r in flat(allg))).items():d.f(k(key),value)
def last11(d):
    joint(d,11,'s_ref','s_pair2','s_f2','s_join2','sr2b','sj2b','soak6')
    d.add('densecheck11','全 Attention 对照模型反向启动试验中的性能与任务检查','16 10 11 10 10 11 11','服务设置|单路吞吐|四路吞吐|八路吞吐|选择题对|数学题对|数学无效',
        [[name,*[fmt(speed(t,i))for i in (0,3,4)],score(t,'ceval')['hit'],score(t,'gsm')['hit'],score(t,'gsm')['invalid']]for name,t in [('不使用草稿','d0q'),('一步独立草稿','d1q'),('三步独立草稿','d3q'),('自训并行预测','dblq')]],'d0q d1q d3q dblq · regular · ceval · gsm')
    for tag in ('d1q','d3q','dblq'):
        pair('d0q',tag)
        for name in ('ceval','gsm'):shift('d0q',tag,name)
    u,v=grouped('s_ref'),grouped('s_join2')
    for i,(x,y)in enumerate(zip(u,v)):
        assert len(x)==len(y)==5 and all(z['rep']==q['rep']for z,q in zip(x,y))
    d.add('delta11','固定输出总量下各组请求的累计用时','13 8 10 13 13 12 12','输入 / 输出|并发|输出数|原耗时（s）|新耗时（s）|节约（s）|耗时降幅',
        [[condition(r),r['key'][0],r['tokens'],fmt(sumf(a,'sec')),fmt(sumf(b,'sec')),fmt(sumf(a,'sec')-sumf(b,'sec')),pct(1-sumf(b,'sec')/sumf(a,'sec'))]for a,b,r in zip(u,v,pair('s_ref','s_join2'))],'s_ref s_join2 · regular · 各组 5 批相加')
    y=rows('qproof13','proof')
    assert sumf(y,'mismatch')==0
    for x in y:
        assert len(x['active'])==len(x['rows'])
        for j,(owner,length,total,b,same)in zip(x['active'],x['rows']):
            assert owner>=0 and length==total-b+j+1 and same
    selectedrows=[x for x in y if x['serial']>=3]
    d.f('stepsok11',len(selectedrows));d.f('rowsok11',sum(len(x['rows'])for x in selectedrows))
def fixed11(d):
    t='aged13'
    v=selected(t,'sentinel')
    assert len(v)==1280 and fields(v,'b')==[1,4,8,16]*320
    assert set(fields(v,'seed'))=={v[0]['seed']}
    src='aged13 · sentinel · aging.py'
    content=[];waves={};tot=0
    for b,y in group(v,lambda r:r['b']).items():
        assert fields(y,'rep')==list(range(320))
        z=flat(fields(y,'rows'));q=group(z,lambda x:x['q'])
        assert len(q)==b and len(z)==b*320 and all(len(a)==320 for a in q.values())
        assert all(x['s']==x['n']==128 for x in z)
        assert sumf(y,'errors')==0 and delta(y,'prefix_cache_hits_total')==0
        assert all(x['delta']['request_success_total']==b for x in y)
        assert all(not x['gauge'][k] for x in y for k in ('kv_cache_usage_perc','num_requests_waiting','num_requests_running','num_preemptions_total'))
        unique=[collections.Counter(fields(r,'a'))for r in q.values()]
        variations=sum(len(u)>1 for u in unique)
        away=sum(320-max(u.values())for u in unique)
        tot+=away
        content.append([b,len(z),fmt(mf(y[:80],'tps')),fmt(mf(y[-80:],'tps')),fmt(mf(y,'tps')),fmt(q95(fields(z,'e2e'))),f'{variations} / {b}',away])
        waves[str(b)+' 路']=[mf(y[i:i+20],'tps')for i in range(0,320,20)]
    d.add('fixed11','保持输入不变连续运行 320 轮后的吞吐与输出一致性','7 9 11 11 11 12 11 9','并发|请求数|前 80 轮|末 80 轮|全程中位|耗时 P95|有变化|偏离数',content,src)
    plot(d,'ager11',[str(n)for n in range(20,321,20)],waves,'输出吞吐中位数（token/s）',src,'line',2.45,xlabel='每 20 轮为一组，横轴为组内最后一轮')
    print('age',v[-1]['elapsed']-v[0]['elapsed']+v[0]['sec'],sumf(v,'sec'),tot,content)
