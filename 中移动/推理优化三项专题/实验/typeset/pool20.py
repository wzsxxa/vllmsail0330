from first20 import *
def pool20(d):
    add=d.add
    tags=['pool6','poolk6'];settings=['未压缩','四位']
    src='pool6 poolk6 · allocation.json · runner.json · poolbench.py · tracesched.py'
    alloc=[jo(RAW/t/'allocation.json')for t in tags]
    samples=[rows(t,'pool')for t in tags]
    events=[rows(t,'events')for t in tags]
    assert all(len(a)==30 and sumf(a,'b')==63 for a in samples)
    same=lambda v:[[(r['req'],r['q'],r['tenant'],r['n'])for r in x['rows']]for x in v]
    assert same(samples[0])==same(samples[1])
    for x in flat(samples):
        assert sumf(x['rows'],'n')==x['b']*x['n']and x['delta']['request_success_total']==x['b']
        assert x['b']==len(x['rows'])
    for t,x,a,s in zip(tags,events,alloc,samples):
        assert x[0]['capacity']==a['blocks']==41 and x[0]['null']==0 and x[-1]['free']==40
        assert sum(r['kind']=='preempt'for r in x)==delta(s,'num_preemptions_total')
        assert sorted(re.search(r'pg\d+_\d+_\d+',v['rid'])[0]for v in x if v.get('status')=='FINISHED_LENGTH_CAPPED')==sorted(fields(flat(fields(s,'rows')),'req'))
        for r in x:
            if r['kind']!='extend':continue
            for ids,refs in zip(r['slots'],r['refs']):
                assert all((k is None and n is None)or(1<=k<41 and n>=1)for k,n in zip(ids,refs))
        assert all(g['count']==16 and g['page']==a['groups'][0]['page']for g in a['groups'])
        assert a['groups'][0]['page']*16*41==a['tensors'][0]['size']
    add('reserve20','固定 2 GiB 预算时两种 KV Cache 的实际分组与分配','11 9 11 12 10 11 12','方式|块长|每层页长|物理块长|可用块数|实际分配|容量估计',[
        [label,u['block'],int(u['page']/1024),fmt(u['page']*16/2**20,3),x[0]['free'],fmt(a['tensors'][0]['size']/2**20,3),runner(t)['size']]for label,t,a,x in zip(settings,tags,alloc,events)for u in [a['groups'][-1]]],src+' · service.log')
    ex=events[0]
    def rec(j,k,evt=ex,rep=0):
        return [r for r in evt if 'pg%02d_%02d_%02d'%(rep,j,k)in r.get('rid','')and r['kind']=='extend']
    def ids(z):return ' '.join(str(v)for v in z)
    def groupname(q):return ids([v[-1]for v in q['slots'][:3]])
    add('pglist20','首条 6800 个 token 的请求在调度时使用的物理编号','11 12 14 29 10','记录次序|已调度量|三组末块|全 Attention 块表|空闲块',
        [[i+1,x['computed'],groupname(x),ids(x['slots'][-1]),x['free']]for i,x in enumerate(rec(0,0))],src+' · events · pool6/pg00_00_00')
    pp=[rec(4,i)[-1]for i in range(3)]
    for ev in events:
        for rep in range(3):
            idsx=[rec(4,i,ev,rep)[-1]['slots'][-1]for i in range(3)]
            assert len(set(tuple(x[:-1]) for x in idsx))==1 and len(set(x[-1]for x in idsx))==3
    data=[x['slots'][-1]for x in pp]
    fig,ax=plt.subplots(figsize=(7.38,2.1))
    ax.axis('off');ax.set_xlim(-1.42,9.12);ax.set_ylim(-.15,3.93)
    for i,label in enumerate(['分支一','分支二','分支三']):
        y=2-i
        ax.text(-.2,y+.4,label,ha='right',va='center',size=10,color=N)
        for j,n in enumerate(data[i]):
            ax.add_patch(patches.Rectangle((j+.06,y+.06),.88,.72,facecolor=N if j<8 else [T,O,P][i],edgecolor='none'))
            ax.text(j+.5,y+.42,str(n),color='white',ha='center',va='center',weight='bold',size=10.5)
    ax.text(-.2,3.3,'逻辑位置',ha='right',va='center',color=FG,size=10)
    for i in range(9):ax.text(i+.5,3.3,str(i),ha='center',va='center',color=FG,size=10)
    writefig(d,'forkmap20',fig,'blocks',data,src+' · pool6/events · pg00_04_*')
    add('forkcheck20','三个分支共享前缀时最后一块的独占关系','10 9 13 12 12 11 9','方式|分支号|前缀块数|共享引用|末块编号|末块引用|复用量',[
        [nm,k+1,len(x['slots'][-1])-1,min(x['refs'][-1][:-1]),x['slots'][-1][-1],x['refs'][-1][-1],hit(samp[4])//3]for nm,ev,samp in zip(settings,events,samples)for k in range(3)for x in [rec(4,k,ev)[-1]]],src+' · events · pool · pg00_04_*')
    src+=' · events · pool'
    names=['首次提交','原会话重访','更换租户','原会话再访','尾部分支','中段改写','六路进入','六路后重访','五路续写','续写后重访']
    def trace(q,i):return [x for x in q if x['index']==i]
    def cond(q,i):
        x=trace(q,i)
        assert len(x)==3 and len(set(map(hit,x)))==1
        return [hit(x[0]),fmt(mf(x,'sec'),3)]
    add('revisit20','十个连续阶段的批次复用量与客户端耗时','14 6 11 10 11 10 11','阶段|并发|输入长度|原复用|原用时|四位复用|四位用时',[
        [names[i],samples[0][i]['b'],samples[0][i]['s'],*flat(cond(q,i)for q in samples)]for i in range(10)],src)
    plot(d,'readagain20',['首次','重访','换租户','再访','改写','六路后','五路后'],{nm:[mf(trace(s,j),'sec')for j in [0,1,2,3,5,7,9]]for nm,s in zip(settings,samples)},'批次耗时（s）',src,'bar',2.53)
    def spl(e,i):
        subset=[r for r in e if r['kind']=='preempt'and int(r['rid'].split('_')[1])==i]
        return len(subset),len({r['rid']for r in subset}),sumf(subset,'computed')
    add('drop20','两种压力负载中的抢占次数和请求完成时间','11 8 9 9 12 11 12','方式|并发|抢占次|涉及请求|进度合计|整批用时|完成 P95',[
        [nm,s[i]['b'],*spl(ev,i),fmt(mf(z,'sec'),3),fmt(q95(fields(flat(fields(z,'rows')),'e2e'))/1000,3)]for i in (6,8)for nm,ev,s in zip(settings,events,samples)for z in [trace(s,i)]],src)
    plot(d,'frees20',[str(i+1)for i in range(10)],{label:[min(r['free']for r in a if r['kind']!='init' and int(r['rid'].split('_')[1])==idx)for idx in range(10)]for label,a in zip(settings,events)},'记录到的最少空闲块数',src,'line',2.48,xlabel='按提交顺序排列的阶段')
    add('end20','三轮显存压力试验完成后核对分配记录与服务计数','11 8 10 10 10 10 9 10','方式|请求数|块表变化|抢占释放|正常释放|最终空闲|输出量|合计时长',[
        [nm,sumf(s,'b'),sum(x['kind']=='extend'for x in ev),sum(x.get('status')=='RUNNING'for x in ev),sum(x.get('status')=='FINISHED_LENGTH_CAPPED'for x in ev),ev[-1]['free'],sumf(flat(fields(s,'rows')),'n'),fmt(sumf(s,'sec'))]for nm,ev,s in zip(settings,events,samples)],src)
