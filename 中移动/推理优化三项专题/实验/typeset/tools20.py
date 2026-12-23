from first20 import *
def tools20(d):
    add=d.add
    x=rows('dia7','dialogs');local=rows('inventory','state')
    assert len(x)==24 and len(local)==1000 and [a['sid']for a in local]==list(range(1000))
    expected=['commit','commit','duplicate','late','owner','gap','ticket']
    assert all(a['actions']==expected and a['correct'] and a['revision']==2 for a in local)
    u,v=(sorted([q for q in x if q['mode']==name],key=lambda r:r['sid'])for name in ('ordered_by_arrival','guarded'))
    assert [y['first']['q']for y in u]==[y['first']['q']for y in v] and all(y['authorized']and len(y['trail'])==4 for y in x)
    assert all(not o['success']and n['success'] for o,n in zip(u,v))
    assert all(t['read_correctly']for r in x for t in r['trail']if t['idx']!=2)
    sr='dia7/dialogs · inventory/state · dialogs.py'
    ops=['首次到达','更正记录','重复更正','旧记录迟到']
    label={'commit':'写入','duplicate':'重复','late':'过期'}
    add('changes20','同一工单的四次返回在两种提交顺序下留下的值','14 10 10 10 11 11 10','到达顺序|应生效值|直接写入|校验决定|校验后值|直接回答|校验回答',[
        [name,b['expected'],a['visible'],label[b['decision']],b['visible'],*[r['model']['reply']if r.get('model')else'—' for r in [a,b]]]for name,a,b in zip(ops,u[0]['trail'],v[0]['trail'])],sr+' · sid=0')
    add('events20','模拟 1000 个会话的事件顺序和提交检查','15 13 19 11 12','事件|传入版本|判断结果|处理次数|保留版本',
        [[a,b,c,sum(z['actions'][j]==expected[j]for z in local),1 if j==0 else 2]for j,(a,b,c)in enumerate([('首次到达',1,'通过并写入'),('正常更正',2,'通过并写入'),('相同事件重发',2,'标识已处理'),('旧版本迟到',1,'版本过期'),('其他业务组',3,'归属不符'),('跳过一版',4,'版本不连续'),('其他工单',3,'工单号不符')])],sr)
    def select(y,l):return [a for a in y if a['lines']==l]
    def at(y,i):return [a['first']if i<0 else a['trail'][i]['model']for a in y]
    lines=[100,300,650]
    add('live20','12 次实际工具查询在更正、重发和迟到之后的回答','9 12 10 11 11 12 12','历史行|首轮长度|有效调用|原来答对|校验答对|原用时|校验用时',[
        [n,fmt(mf(at(b,-1),'s'),1),sumf(b,'authorized'),sumf(a,'success'),sumf(b,'success'),fmt(mf(a,'overall'),3),fmt(mf(b,'overall'),3)]for n in lines for a,b in [(select(u,n),select(v,n))]],sr)
    stages=['请求查询','首次返回','更正后','迟到后']
    add('replied20','650 行历史记录中各次发给模型的实际输入和复用','14 10 11 11 10 10 11','步骤|输入中位|实际命中|复用比例|输出总数|耗时中位|答对次数',
       [[nm,mf(p,'s'),med(map(hit,p)),pct(sum(map(hit,p))/sumf(p,'s')),sumf(p,'n'),fmt(mf(p,'sec'),3),sumf(t,'authorized')if j<0 else sum(z['trail'][j]['correct']for z in t)]for nm,j in zip(stages,[-1,0,1,3])for t in [select(v,650)]for p in [at(t,j)]],sr)
    plot(d,'statewait20',stages,{str(n)+' 行':[mf(at(select(v,n),i),'sec')for i in [-1,0,1,3]]for n in lines},'收到完整回答的时间（s）',sr,'bar',2.71,fmtvalue=2)
    flow(d,'reply20',[
        ['身份核对','读取会话标识\n和允许的工单号','检查事件所属业务组\n及返回对象','确定写入范围'],
        ['顺序核对','检查事件是否已处理\n读取已提交版本','拒绝迟到或跳号\n写入连续的新版本','更新有效记录'],
        ['模型调用','读取已提交的值\n构造工具返回','保留已有会话的前缀\n附加本次查询','核对答案及版本']
    ],sr)
def vision20(d):
    sr='desktop/imgbench.jsonl · photobench.py · proofA_ref · visionA'
    y=rows('desktop','imgbench')
    add=d.add;w=[1440,1152,960,768];cases=['seed','tail','fresh','head','update']
    labels=['初始画面','只改图后文字','更换复用范围','只改图前文字','改用后续画面']
    assert len(y)==160 and len(set(fields(y,'id')))==8
    for a in group(y,lambda z:z['idx']).values():
        assert fields(a,'kind')==cases and len(set(fields(a[:4],'digest')))==1
        assert a[4]['source']!=a[0]['source'] and all(z['output']==16 for z in a)
    def subset(n,k):return [a for a in y if a['kind']==k and a['width']==n]
    def mm(v):return int(delta(v,'mm_cache_hits_total'))
    add('screen20','八张相同来源的桌面图按四种宽度重新编码与推理','9 9 11 11 10 10 10 10','图宽|图高|PNG 大小|编码字符|准备耗时|输入长度|首响|完整响应',[
        [n,round(n*900/1440),fmt(mf(a,'count')/1024),mf(a,'chars'),fmt(mf(a,'prep')),mf(a,'n'),fmt(mf(a,'ttft')),fmt(mf(a,'ms'))]for n in w for a in [subset(n,'seed')]],sr)
    add('picture20','保留或改变图文输入时两类缓存的实际命中','16 8 10 12 11 11 11','改动|次数|图像命中|前缀命中|输入总数|首响|完整响应',[
        [nm,len(x),mm(x),sum(map(hit,x)),sumf(x,'n'),fmt(mf(x,'ttft')),fmt(mf(x,'ms'))]for nm,k in zip(labels,cases)for x in [subset(1440,k)]],sr)
    add('widthhit20','只改图后文字时各分辨率下能复用的输入与响应时间','10 11 11 11 12 12 11','图宽|图像命中|前缀命中|命中比例|原首响|再访首响|首响降幅',
       [[n,mm(b),int(med(map(hit,b))),pct(sum(map(hit,b))/sumf(b,'n')),fmt(mf(a,'ttft')),fmt(mf(b,'ttft')),signedpct(1-mf(b,'ttft')/mf(a,'ttft'))]for n in w for a,b in [(subset(n,'seed'),subset(n,'tail'))]],sr)
    plot(d,'visionwait20',[str(n)for n in w],{labels[j]:[mf(subset(n,cases[j]),'ttft')for n in w]for j in [0,1,2]},'首次响应（ms）',sr,'bar',2.77,xlabel='输入图片宽度（像素）')
    heat(d,'imguse20',[str(n)+' 像素'for n in w],['初始','改后文','换范围','改前文','换画面'],[[mm(subset(n,k)) for k in cases]for n in w],sr,0,'',height=1.9)
    print('Repeated',[(t,sum(y['reuse']for x in visits(t)for y in x['steps']),sumf(visits(t),'rounds'))for t in ['proofA_opt','proofB_opt','proofC_opt']])
def cold20(d):
    a,b=[rows('desktop',t)for t in ('imgbench','imgfresh')]
    keys=('id','idx','width','view','kind','source','digest','count','n','output')
    assert len(a)==len(b)==160 and [tuple(r[k]for k in keys)for r in a]==[tuple(r[k]for k in keys)for r in b]
    def mm(x):return int(delta(x,'mm_cache_hits_total'))
    def subset(s,n,t):return [j for j in s if j['width']==n and j['kind']==t]
    src='desktop/imgbench · imgfresh · visionA · cold2 · photobench.py'
    cells=[]
    for n in (1440,1152,960,768):
        x,y=[subset(v,n,'seed')for v in (a,b)]
        z,q=[subset(b,n,k)for k in ('tail','update')]
        assert len(x)==len(y)==len(z)==len(q)==8
        cells.append([n,mm(x),mm(y),mm(z),mm(q),int(med(map(hit,z))),fmt(mf(y,'ttft')),fmt(mf(z,'ttft'))])
    d.add('newimg20','重新启动视觉服务后用相同的画面和问题重复五步访问','9 9 9 9 9 10 11 11','图宽|旧首命中|新首命中|再访命中|换图命中|前缀量|新首响|再访首响',cells,src)
