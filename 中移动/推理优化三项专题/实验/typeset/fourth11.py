from data import *
from plots import *
def jumbo(d):
    tags=['dense235','experts355','experts671','experts1000']
    labs=['235B','355B','671B','1T']
    checks=[jo(RAW/'inventory'/(tag+'_guard.json'))for tag in tags]
    nums=[jo(RAW/'inventory'/(tag+'.json'))for tag in tags]
    for c,v in zip(checks,nums):
        assert c['ok'] and c['n']==v['tensors'] and sum(c['volumes'].values())==v['bytes']
        assert sum(q['head']for q in v['shards'])==v['head'] and sum(q['pos']for q in v['shards'])==v['bytes']
    d.add('large11','四套大规模检查点的索引和分片头核对结果','10 8 9 11 11 12 12','标称规模|分片|主干层|张量数|头部 MiB|有效 GiB|解析耗时',
        [[n,v['files'],v['depth'],v['tensors'],fmt(v['head']/2**20),fmt(v['bytes']/2**30),fmt(med(c['latency_ms'][1:]))]for n,c,v in zip(labs,checks,nums)],'inventory/{dense235, experts355, experts671, experts1000} · 模型索引 · guard')
    d.add('largeextra11','索引总量字段与实际张量区间的对照','9 17 17 15 10','规模|索引总量原值|有效字节数|相符的统计量|附加张量',
        [[n,c['declared'],v['bytes'],{'physical':'有效字节数','elements':'元素个数','logical_bf16':'按每项 2 字节'}[c['types']],c['categories'].get('nextn',0)]for n,c,v in zip(labs,checks,nums)],'inventory/*_guard.json · inventory/*.json')
    d.f('nshards11',sumf(nums,'files'));d.f('ntensors11',sumf(nums,'tensors'))
    fig,axes=plt.subplots(2,2,figsize=(7.5,3.45),sharey=False)
    records=[]
    for ax,n,v in zip(axes.flat,labs,nums):
        obj=[s['pos']/2**30 for s in v['shards']]
        records.append([n,*obj])
        ax.plot(range(1,len(obj)+1),obj,color=T,marker='o',lw=1.0,markersize=1.75)
        ax.set_xlabel('文件序号',fontsize=10,labelpad=1.8)
        ax.set_xlim(.3,len(obj)+.6);ax.set_ylim(0,max(obj)*1.31)
        ax.text(.05,.94,n,transform=ax.transAxes,ha='left',va='top',fontsize=10.6,fontweight='bold',color=N)
        ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.set_axisbelow(True);ax.grid(axis='y',color='#E4E8EC',lw=.6)
        ax.tick_params(labelsize=9.1)
    for ax in axes[:,0]:ax.set_ylabel('有效量（GiB）',fontsize=10)
    fig.tight_layout(h_pad=.96,w_pad=1)
    writefig(d,'largeplot11',fig,'smallmultiples',records,'inventory/* · shards · 文件名按字典序')
def maxrun(x):
    return max(len(list(group))for k,group in it.groupby(x['ids']))
def allregular(t):
    return flat(fields(selected(t,'regular'),'rows'))
def family(d):
    add=d.add
    checks=[('混合主干','hybrid','s_ref'),('稠密结构','gl9','gg9'),('稀疏结构','ds16','ds15'),('视觉模型文本侧','k16','kk2')]
    inv=lambda k:jo(RAW/'inventory'/(k+'.json'))
    add('family11','四种结构完成文本推理服务的装载记录','16 8 9 10 11 11 11','模型结构|分片|张量|主干层|读取（s）|模型 GiB|就绪（s）',
        [[name,len(p['shards']),p['tensors'],len(p['perlayer']),fmt(v['read']),fmt(v['memory']),fmt(v['ready'])]for name,k,t in checks for p,v in [(inv(k),runner(t))]],'inventory/{hybrid, gl9, ds16, k16} · s_ref gg9 ds15 kk2 / service.log')
    add('smoke11','相同长度下四类模型的文本请求及小样本检查','16 10 10 10 10 11 11','模型结构|单路 TTFT|单路吞吐|四路 TTFT|四路吞吐|选择题正确|数学题正确',
        [[name,fmt(tt(t,0,b)),fmt(speed(t,0,b)),fmt(tt(t,i,b)),fmt(speed(t,i,b)),sumf(sorted(rows(t,'ceval'),key=lambda a:a['i'])[:128],'hit'),sumf(sorted(rows(t,'gsm'),key=lambda a:a['i'])[:64],'hit')]for name,k,t in checks for i,b in [(3,'regular')if t=='s_ref'else(1,'test')]],'s_ref regular · gg9 ds15 kk2 test · CE 前 128 · GSM 前 64')
    info=[('仅低比特','kw10','INT8','四位','关闭'),('仅压缩与预测','kmtp9','BF16','四位','两步'),('仅投影与预测','wmtp8','INT8','BF16','两步'),('三项直接组合','km13','INT8','四位','两步'),('逐行处理后','live11','INT8','四位','两步')]
    def test(t):
        file='gsm_screen'if t!='km13'else'gsm'
        return sorted(rows(t,file),key=lambda x:x['i'])[:64]
    add('diag11','按投影、KV Cache 与预测方式拆分的故障对照','15 9 10 9 11 10 11','服务组合|投影|KV Cache|预测头|重复请求数|有效答案|答对题数',
        [[txt,w,kv,h,sum(maxrun(x)>=32 for x in allregular(t)),sum(r['pred']is not None for r in test(t)),sumf(test(t),'hit')]for txt,t,w,kv,h in info],
        'kw10 kmtp9 wmtp8 km13 live11 · regular · gsm_screen · km13 gsm[:64]')
    labs=['低比特单步','压缩与预测','投影与预测','三项直接组合','逐行处理后']
    plot(d,'diagfig11',labs,{s:[f([maxrun(x)for x in allregular(t)])for _,t,*_ in info]for s,f in [('中位数',med),('最大值',max)]},'连续相同 token 的个数','kw10 kmtp9 wmtp8 km13 live11 · regular · ids','bar',2.53,fmtvalue=0)
    q=rows('inventory','causal')
    add('rowtest11','静态图回放中各类验证行的映射核验','11 11 12 12 12 11','请求数|回放组数|有效行|填充行|含空请求|通过组数',
        [[b,len(x),sumf(x,'valid'),sumf(x,'pad'),sum(0 in r['q']for r in x),sumf(x,'match')]for b,x in group(q,lambda y:y['batch']).items()],'inventory/causal')
    flow(d,'livegraph11',[
        ['请求区间','读取各段起止','定位当前行','取得段内序号','校验写入槽位'],
        ['历史长度','读取实时总长','扣除右侧行数','校验长度范围','写入本行长度'],
        ['物理页表','查找请求归属','复用对应页号','按行读取历史','屏蔽无效输出']
    ],'src/causal.py')
def verified(d):
    add=d.add
    cases=[('原版 BF16','s_ref'),('投影与两步预测','wmtp8'),('投影与四位存储','kw10'),('直接叠加两步预测','km13'),('逐行处理第一次','live11'),('逐行处理同卡复验','live13')]
    add('recover11','低比特与两步预测组合修复前后的完整题集结果','17 10 10 10 11 10 11','服务设置|选择题答对|数学题答对|格式无效|达到上限|答对转错|答错转对',
        [[label,score(t,'ceval')['hit'],p['hit'],p['invalid'],p['limit'],z['lost']if t!='s_ref'else'—',z['fixed']if t!='s_ref'else'—']for label,t in cases for p,z in [(score(t,'gsm'),shift('s_ref',t,'gsm'))]],
        's_ref wmtp8 kw10 km13 live11 live13 · ceval · gsm')
    add('recperf11','同一卡上低比特单步与逐行验证的有效服务吞吐','13 8 11 11 11 12','输入 / 输出|并发|原版 BF16|低比特单步|两步修复后|相对单步',
        [[f'{s} / {n}',b,fmt(speed('g13',i)),fmt(a['a']),fmt(a['b']),signedpct(a['gain'])]for i,a in enumerate(pair('kw13','live13'))for b,s,n,_ in [a['key']]],'g13 kw13 live13 · regular')
def trace_rows(d):
    a=rows('qlens4','lens');b=rows('qlense4','lens')
    # Exclude engine startup probes. The 4 recorded user requests are the last four groups.
    series=[list(group(items,lambda x:x['serial']).values())[-4:]for items in (a,b)]
    graph,open_loop=series
    calls=rows('qlens4','requests');eager=rows('qlense4','requests')
    assert all((x['s'],x['q'])==(y['s'],y['q'])for x,y in zip(calls,eager))
    out=[]
    for i,(cap,normal)in enumerate(zip(*series)):
        assert cap[0]['live']==normal[0]['live']==calls[i]['s']+3
        assert all(x['capture']==1 and x['cpu']==3 and x['branch']==2 for x in cap)
        assert all(x['branch']==1 for x in normal)
        out.append([calls[i]['s'],len(cap),cap[0]['live'],cap[0]['cpu'],cap[-1]['live'],len(normal),sum(x['live']!=x['cpu']for x in normal)])
    d.add('rowtrace11','两种执行方式在第一处四位 Attention 的验证记录','9 10 11 12 11 11 11','输入长度|回放次数|首次实长|捕获时长度|末次实长|逐算子轮数|上界偏大',
          out,'qlens4 qlense4 · requests · lens · 最后 4 个独立请求')
    u=graph[0];v=open_loop[0]
    lines={'普通执行的实际总长':[x['live']for x in v],'原图回放的实际总长':[x['live']for x in u],'原图采用的分支长度':[x['cpu']for x in u]}
    fig,ax=plt.subplots(figsize=(7.4,2.56));frame(ax,'历史与本轮合计（token）')
    for j,(label,y)in enumerate(lines.items()):
        ax.plot(range(1,len(y)+1),y,label=label,color=COL[j],marker='o'if j==1 else None,markersize=3.4,lw=1.7,linestyle='--'if j==2 else '-')
    ax.set_xlim(1,len(v));ax.set_ylim(-5,250);ax.set_xlabel('同一请求的验证轮次')
    legend(ax,list(lines));writefig(d,'rowtraceplot11',fig,'traces',lines,'qlens4 qlense4 · lens · 128 token 输入')
    p=rows('inventory','causal');assert len(p)==600 and sumf(p,'match')==600
    d.f('qcases11',sumf(p,'valid'));d.f('qpad11',sumf(p,'pad'))
