from first20 import *
def wire20(d):
    add=d.add
    a=selected('wire14','wire')
    pp=group(a,lambda q:(q['s'],q['chunk']))
    sizes=[128,2048,8192,16384,32768]
    for n in sizes:
        u,v=pp[n,1],pp[n,8192]
        assert len(u)==len(v)==4 and all(x['s']==x['echo']and x['n']==len(x['events'])==64 for x in u+v)
        assert all(fields(u,k)==fields(v,k)for k in ('q','a','rep'))
        assert all(z['delta']['prefix_cache_hits_total']==0 for z in u+v)
    src='wire14/wire.jsonl · wire.py · same prompt and output digests'
    def latency(q,metric='time_to_first_token'):return med(r['metrics'][metric+'_seconds_sum']for r in q)
    def post(q):return med(1000*(r['events'][-1][1]-r['ttft'])/63 for r in q)
    add('wire20','连续流按单字节与分块读取时服务端和客户端的时间','10 12 11 11 11 11 11','输入长度|首行字节|原服务端|新服务端|原客户端|新客户端|客户端差值',
        [[n,med(r['sizes'][0]for r in u),fmt(latency(u),3),fmt(latency(v),3),fmt(mf(u,'ttft'),3),fmt(mf(v,'ttft'),3),fmt(mf(u,'ttft')-mf(v,'ttft'),3)]for n in sizes for u,v in [(pp[n,1],pp[n,8192])]],src)
    add('drain20','读取方式改变前后 64 个输出 token 的到达节奏','10 10 10 11 11 11 11','输入长度|原间隔|新间隔|原 CPU|新 CPU|原总时长|新总时长',
       [[n,fmt(post(u)),fmt(post(v)),fmt(mf(u,'cpu'),3),fmt(mf(v,'cpu'),3),fmt(mf(u,'elapsed'),3),fmt(mf(v,'elapsed'),3)]for n in sizes for u,v in [(pp[n,1],pp[n,8192])]],src)
    plot(d,'wirecpu20',[str(n)for n in sizes],{'逐字节读取':[mf(pp[n,1],'cpu')for n in sizes],'按块读取':[mf(pp[n,8192],'cpu')for n in sizes],'服务端生成时间':[latency(pp[n,8192],'request_decode_time')for n in sizes]},'耗时（s）',src,'line',2.55,xlabel='输入 token 数')
    fig,ax=plt.subplots(figsize=(7.45,2.37));frame(ax,'距离提交请求的时间（s）')
    rec={}
    for i,k in enumerate([1,8192]):
        x=pp[32768,k][0];y=[w[1]for w in x['events']]
        label=['逐字节读取','按块读取'][i]
        ax.plot(range(1,65),y,marker='o',ms=2.3,color=COL[i],label=label)
        rec[label]=y
    ax.set_xlabel('客户端读到的输出序号');ax.set_ylim(14,25);ax.set_xlim(-1,66);legend(ax,rec)
    writefig(d,'emit20',fig,'trace',rec,src+' · rep=0 · s=32768')
def prefix20(d,peer='wire14',small='wirek14',disabled='wiren14'):
    tags=[disabled,peer,small]
    for tag in tags:assert len(rows(tag,'prefix'))==120
    matched(tags,'prefix')
    d.f('closed20',fmt(sum(r['wall']for r in rows(disabled,'prefix')if r['test']=='same')))
    add=d.add
    lengths=[512,784,1568,3072,4096,8192,16384,32768]
    src=' '.join(tags)+' · prefix.jsonl · wire.py · sessions.py'
    def tt0(t,l,k='same'):return mf(pref(t,l,k),'ttft')
    def got(t,l,k='same'):return med(map(hit,pref(t,l,k)))
    for l in lengths:
        for t,w in [(peer,784),(small,3072)]:
            assert got(t,l)==(l-1)//w*w,(t,l,got(t,l))
            assert got(t,l)==got(t,l,'tail')and got(t,l,'first')==0
            assert got(disabled,l)==0
    add('block20','输入相同时引擎实际复用量与第一次响应的等待','10 10 10 11 11 11 11','输入长度|原复用|四位复用|关闭复用|原配置|四位|用时差',
        [[l,got(peer,l),got(small,l),*[fmt(tt0(t,l))for t in tags],signed(tt0(small,l)-tt0(peer,l))]for l in lengths],src)
    cases=['cold','same','tail','mid','first'];names=['初次提交','输入相同','改动末尾','改动中部','改动开头']
    add('at20','输入 8192 个 token 时改变一个位置后的服务端命中和等待','14 9 11 11 11 11 11','输入状态|改动点|原复用|四位复用|关闭复用|原配置|四位',
        [[nm,pref(peer,8192,k)[0]['at']if k not in ['cold','same']else'—',got(peer,8192,k),got(small,8192,k),*[fmt(tt0(t,8192,k))for t in tags]]for nm,k in zip(names,cases)],src)
    heat(d,'reuse20',['原配置 · 不变','原配置 · 改中部','四位 · 不变','四位 · 改中部'],[str(x)for x in lengths],[[got(t,x,k)/x*100 for x in lengths]for t in [peer,small]for k in ['same','mid']],src,1,'%',height=2.35,lo=0,hi=100)
    add('steadykv20','两种 KV Cache 下 24 次原文重访按实际输入量汇总','13 9 12 11 11 11 11','配置|请求数|总输入|命中总量|命中比例|首次累计|重访累计',[
       [nm,len(x),sumf(x,'s'),sum(map(hit,x)),pct(sum(map(hit,x))/sumf(x,'s')),fmt(sumf(y,'wall')),fmt(sumf(x,'wall'))]for t,nm in zip(tags,['关闭复用','未压缩','四位']) for x,y in [tuple([a for a in rows(t,'prefix')if a['test']==k]for k in ['same','cold'])]],src)
def branch20(d):
    add=d.add
    src='branch3 branchk3 · branch · anchor.py · buffer.py'
    cells=[]
    methods=['direct','left','late']
    for nm,t in [('原配置','branch3'),('四位','branchk3')]:
        x=selected(t,'branch')
        for n in [4096,8192]:
            tr={k:[u for u in x if u['n']==n and u['mode']==k]for k in methods}
            base=tr['direct']
            for mode in methods:
                g=tr[mode]
                assert len(g)==5
                assert [fields(a['rows'][-3:],'q')for a in g]==[fields(a['rows'],'q')for a in base]
                v=[a['rows'][-3:]for a in g]
                cells.append([nm,n,{'direct':'直接','left':'前 1/2','late':'前 7/8'}[mode],*(int(med(hit(p[i])for p in v))for i in [0,1,2]),fmt(med(sumf(p['rows'],'sec')for p in g))])
    add('anchor20','在第一次完整处理前保存不同位置的前缀对三次访问的影响','11 9 9 11 11 11 10','配置|长度|预读|首次命中|再访命中|三访命中|总用时',cells,src)
def balanced20(d):
    src='wire14 wirek14 wiren14 · context · wire.py'
    a='wire14';b='wirek14';c='wiren14'
    q=pair(a,b,'context');w=pair(a,c,'context')
    assert all(delta(selected(k,'context'),'prefix_cache_hits_total')==0 for k in (a,b,c))
    d.add('steadyin20','统一按块接收且不命中历史前缀时的长输入完整复测','10 11 10 10 10 10 10 10','输入长度|关闭时首响|原首响|四位首响|原 TPOT|四位 TPOT|原全程|四位全程',
          [[p['key'][1],*[fmt(x/1000,3)for x in (v['b_tt'],p['a_tt'],p['b_tt'])],fmt(p['a_tp']),fmt(p['b_tp']),fmt(p['a_ms']/1000,3),fmt(p['b_ms']/1000,3)]for p,v in zip(q,w)],src)
def howbranch20(d):
    src='branch3 branchk3 · branch · anchor.py'
    nms=[];rs=[];qs=[];es=[];rvs=[]
    for tag,nm in [('branch3','未压缩'),('branchk3','四位')]:
        v=selected(tag,'branch')
        for l in [4096,8192]:
            z=group([r for r in v if r['n']==l],lambda r:r['mode'])
            for key in ('direct','left','late'):
                a=z[key];direct=z['direct']
                assert len(a)==len(direct)==5
                for x,y in zip(direct,a):
                    assert all(t['n']==32 for t in y['rows'][-3:])
                    assert x['rep']==y['rep']and fields(x['rows'],'q')==fields(y['rows'][-3:],'q')
                nms.append(nm+' '+str(l));rs.append(med(sumf(y['rows'],'sec')for y in a))
                qs.append(sum(sumf(x['rows'],'sec')>sumf(y['rows'],'sec')for x,y in zip(direct,a)))
                es.append(sum(u['a']==w['a']for x,y in zip(direct,a)for u,w in zip(x['rows'],y['rows'][-3:])))
                rvs.append(med(v['rows'][-3]['sec']for v in a))
    plot(d,'readbranch20',nms[::3],{k:rs[j::3]for j,k in enumerate(['直接处理','预读前半段','预读前八分之七'])},'累计用时（s）',src,'bar',2.53)
    print('branch details',qs,es,[fmt(k)for k in rvs])
