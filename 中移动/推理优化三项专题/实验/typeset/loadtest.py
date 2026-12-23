"""Pair the two six-stage pipelines across the cache-capacity boundary."""
from fullscale import *
views235=[('load6orig','原装载'),('load6lean','精简装载')]
def series235(t):
    config=confu(t)
    assert config['cards']==list(range(4,10)) and config['env']['VLLM_PP_LAYER_PARTITION']=='15,16,16,16,16,15'
    assert ('moepipe.Lean'in config['cmd'])==(t=='load6lean')
    a=rows(t,'pressure')
    assert a[0]['rep']==-1 and len(a)==10
    regs=a[1:]
    assert fields(regs,'b')==[12,13,16,13,16,12,16,12,13]
    seen=set()
    for r in regs:
        assert r['s']==7808 and r['n']==384 and len(r['rows'])==r['b']
        assert r['delta']['request_success_total']==r['b']
        assert not any('error'in g for _,g in r['gauges'])
        assert all(v['n']==384 for v in r['rows'])
        assert r['salt'] not in seen
        seen.add(r['salt'])
        for s in r['rows']:
            assert s['s']==7808 and s['n']==len(s['ids'])==384 and s['q']not in seen
            seen.add(s['q'])
            assert sum(z[0]for z in s['t'])==384 and s['ttft']==s['t'][0][1]
            assert math.isclose(s['done']-s['offset'],s['e2e']/1000,rel_tol=.005,abs_tol=.1)
        assert math.isclose(r['tps'],r['b']*384/r['sec'],rel_tol=1e-7)
    grouped=group(regs,lambda r:r['b'])
    return grouped
def gauge235(r,k):
    return max(x[k]for t,x in r['gauges']if k in x)
def stats235(seq):
    v=flat(fields(seq,'rows'))
    return dict(pre=delta(seq,'num_preemptions_total'),hits=delta(seq,'prefix_cache_hits_total'),
        high=max(gauge235(r,'num_requests_running')for r in seq),
        occupancy=max(gauge235(r,'kv_cache_usage_perc')for r in seq),sec=mf(seq,'sec'),
        head=mf(v,'ttft')/1000,last=med(max(fields(x['rows'],'ttft'))for x in seq)/1000,
        p95=q95(fields(v,'e2e'))/1000,rate=mf(seq,'tps'))
def pressure13(d):
    src='load6orig load6lean · pressure.jsonl · service.log · src/pressure235.py · env/pressure235.sh'
    a,b=[series235(k)for k,h in views235]
    cells=[]
    for k,h in views235:print(k,'size',runner(k)['size'],'load',mems(k),'bits',tag(k)['cards'])
    for n in (12,13,16):
        q=compare(a[n],b[n],'pressure')
        l,r=[stats235(seq)for seq in [a[n],b[n]]]
        print('paired',n,q,l,r)
        for seq in [a[n],b[n]]:
            print([(fmt(x['sec']),int(x['delta']['num_preemptions_total']),gauge235(x,'num_requests_running'),gauge235(x,'kv_cache_usage_perc'),int(x['delta']['prefix_cache_hits_total'])) for x in seq])
        cells.append([n,n*8192,int(l['pre']),int(r['pre']),fmt(l['last']),fmt(r['last']),fmt(l['sec']),fmt(r['sec'])])
    d.add('pressure13','六段流水处理长请求时的抢占次数和三批服务时间中位数',
      '7 12 11 11 12 12 11 11','并发|满长需求|原抢占|新抢占|原最迟首响|新最迟首响|原整批|新整批',cells,src)

    response_order(d,a[16],b[16],src)
    inside235(d,a[13][0],b[13][0],src)

def by_arrival(group):
    assert len(group)==3 and all(len(r['rows'])==16 for r in group)
    trials=[sorted(v/1000 for v in fields(r['rows'],'ttft'))for r in group]
    return [med(q)for q in zip(*trials,strict=True)]
def response_order(d,a,b,src):
    from plots import plot
    lines={name:by_arrival(t)for name,t in [('原装载',a),('精简装载',b)]}
    print('ranked',[[fmt(v)for v in seq]for seq in lines.values()])
    plot(d,'order235',[str(k+1)for k in range(16)],lines,'首个 token 用时（s）',src,
         style='line',height=2.75,xlabel='按每条请求的 TTFT 由小到大排序')
def biggest_pause(r):
    series=r['rows']
    assert len(series)==r['b']
    pause,index,after=max(((b[1]-a[1])/1000,i,j)for i,rr in enumerate(series)
         for j,(a,b)in enumerate(zip(rr['t'],rr['t'][1:]),1))
    line=series[index]
    when=line['offset']+line['t'][after-1][1]/1000
    return index,after,when,pause
def preempt_records(r):
    records=[]
    for (a,x),(b,y) in zip(r['gauges'],r['gauges'][1:]):
        diff=int(y['num_preemptions_total']-x['num_preemptions_total'])
        if diff:
            first=sum(u['ttft']/1000+u['offset']<a for u in r['rows'])
            end=sum(u['done']<b for u in r['rows'])
            records.append([a,b,diff,first,end,int(y['num_requests_running']),int(y['num_requests_waiting'])])
    assert sum(z[2]for z in records)==r['delta']['num_preemptions_total']
    return records
def inside235(d,a,b,source):
    from plots import plt,writefig,frame,N,T,O,legend
    assert a['rep']==b['rep']==0 and a['b']==b['b']==13
    k,j,when,gap=biggest_pause(a)
    records=preempt_records(a)
    assert len(records)==1 and not preempt_records(b)
    first,last,count,users,end,running,waiting=records[0]
    left,right=a['rows'][k],b['rows'][k]
    assert left['q']==right['q'] and first<=when<=last
    assert all(n==1 for sample in (left,right) for n,t in sample['t'])
    print('inside235',k+1,j,when,gap,records,'opt at same boundary',(right['t'][j][1]-right['t'][j-1][1])/1000)
    chart={}
    fig,ax=plt.subplots(figsize=(7.5,2.7))
    frame(ax,'累计收到的 token')
    x0=left['t'][j-1][1]/1000
    x1=left['t'][j][1]/1000
    ax.axvspan(x0,x1,color='#C46533',alpha=.085,linewidth=0)
    for name,row,shade in [('原装载',left,N),('精简装载',right,T)]:
        times=[0.]+[v[1]/1000 for v in row['t']]
        totals=list(range(len(times)))
        chart[name]=[times,totals]
        ax.step(times,totals,where='post',color=shade,lw=2,label=name)
    ax.annotate('',xy=(x1,j-26),xytext=(x0,j-26),arrowprops=dict(arrowstyle='<->',color=O,lw=1.5))
    ax.text((x0+x1)/2,j-42,f'两次输出相隔 {gap:.2f} s',color=O,fontsize=10.4,va='top',ha='center')
    ax.set_xlabel('请求发出后的时间（s）')
    ax.set_xlim(0,50)
    ax.set_ylim(0,400)
    ax.set_yticks([0,112,192,288,384])
    legend(ax,chart)
    writefig(d,'pause235',fig,'delivery',chart,source)
