from data import *
from plots import *
stylelabels=['数值分析','代码生成','逐行复制','JSON 工单']
def timings(t):
    a=rows(t,'steps_0');parts=list(group(a,lambda r:r['seq']).values())
    assert len(parts)==16 and all(len(g)==24 for g in parts)
    p=flat(parts[1:4]);q=rows(t,'slices')[1:4]
    v=acceptance([dict(delta=x['diff'])for x in q])
    return dict(m=mf(p,'model_ms'),total=mf(p,'entire_ms'),draft=mf(p,'draft_ms')if 'draft_ms'in p[0]else 0,
        samp=mf(p,'sample_ms'),accept=v['per'],width=p[0]['sizes'][0],rows=p)
def cpu(d):
    add=d.add
    a=rows('inventory','micro_proj');b=rows('inventory','micro_low')
    x={(v['tp'],v['m'],0 if v['mode']=='separate' else v['align']):v for v in a}
    z={(v['item'],v['m'],v['bits'],v['mode']):v for v in b}
    sizes=[1,2,3,4,8,16,32,64,128,256,512,2048]
    add('project11','两项输入投影合并前后的单次计算时间','10 11 11 11 12 11','行数|分开（μs）|直接合并|对齐 128|对齐 256|对齐 128 变化',
        [[m,*[fmt(x[1,m,k]['us'])for k in (0,1,128,256)],signedpct(x[1,m,128]['us']/x[1,m,0]['us']-1)]for m in [1,3,8,32,64,128,256,512,2048]],'inventory/micro_proj')
    plot(d,'packfig11',list(map(str,sizes)),{n:[100*(x[1,m,k]['us']/x[1,m,0]['us']-1)for m in sizes]for n,k in [('直接合并',1),('对齐到 128 的倍数',128),('对齐到 256 的倍数',256)]},'用时变化（%）','inventory/micro_proj','line',2.65,xlabel='输入行数',base=0)
    add('packservice11','投影合并前后的服务吞吐与整批时间','13 8 11 11 10 12','输入 / 输出|并发|分开投影|合并投影|吞吐变化|节约（ms）',
        [[f'{s} / {n}',r,fmt(p['a']),fmt(p['b']),signedpct(p['gain']),fmt(p['a_ms']-p['b_ms'])]for p in pair('s_ref','s_pair2')for r,s,n,_ in [p['key']]],'s_ref s_pair2 · regular')
    linear=[('bf',16),('sep',8),('auto',8),('sep',4),('auto',4)]
    add('lowpeak11','单行门控与上投影的增量显存、用时及误差','17 9 11 11 12 12','执行方式|位宽|增量（MiB）|用时（μs）|相对 BF16|相对解包值',
        [[{'bf':'原始矩阵','sep':'先还原再乘','auto':'融合计算'}[mode],bit,fmt(x['peak']/2**20),fmt(x['us']),fmt(x['rel'],6),fmt(x['against_decoded'],6)if bit!=16 else '—']for mode,bit in linear for x in [z['gate',1,bit,mode]]],'inventory/micro_low')
    sm=[1,4,8,16,32,64,128,256,512]
    add('lowmm11','门控与上投影在不同输入行数下的计算时间','8 10 11 11 11 11','行数|BF16|INT8 解包|INT8 融合|INT4 解包|INT4 融合',
        [[m,*[fmt(z['gate',m,k,mode]['us'])for mode,k in linear]]for m in sm],'inventory/micro_low')
    targets={'门控与上投影':'gate','下投影':'down','QKVZ 投影':'qkv','输出投影':'out'}
    heat(d,'lowgrid11',list(targets),list(map(str,sm)),[[z[name,m,8,'sep']['us']/z[name,m,8,'auto']['us'] for m in sm]for name in targets.values()],'inventory/micro_low',2,height=1.88)
    add('lowstore11','自适应投影与四位 KV Cache 的参数转换记录','18 14 14 14','服务组合|转换前（GiB）|峰值（GiB）|转换后（GiB）',
        [[title,*[fmt(v[k]/2**30,3)for k in ('start','peak','end')]]for tag,title in [('kw13','单步生成'),('km13','两步原生预测')]for v in [jo(RAW/tag/'conversion.json')]],'kw13 km13 · conversion.json')
    flow(d,'cast11',[
        ['单行输入','准备通道增益','输入按通道缩放','读取低位权重','乘加后写出'],
        ['多行输入','检查激活误差','逐行生成尺度','分块整数乘加','合并行列尺度'],
        ['敏感投影','保留 BF16 输入','读取权重编码','按行数选择解包','写回 BF16 结果']
    ],'量化专题/实验/scripts/adaptive.py · weights.py · lowbit.py')
def ar(d):
    add=d.add
    flow(d,'accept11',[
        ['全部命中','已确认前缀','起草 A B C','目标给出 A B C D','提交 A B C D'],
        ['第二处失配','已确认前缀','起草 A B C','目标前两项为 A X','只提交 A X'],
        ['第一处失配','已确认前缀','起草 A B C','目标首项为 Y','只提交 Y']
    ],'贪心验证规则示例，字母仅作示意')
    a=jo(RAW/'inventory'/'draft.json')
    add('vocab11','独立草稿接入时检查的 ID 范围与矩阵行数','22 13 13 13','检查项|目标模型|原草稿模型|调整后草稿',
        [['实际映射的 token 数',*[a['nominal']]*3],['已映射的最大 ID',*[a['max_id']]*3],['配置中的词表大小',a['target'],a['draft'],a['target']],
         ['多于实际映射的行数',a['target']-a['nominal'],a['draft']-a['nominal'],a['target']-a['nominal']]],'inventory/draft.json · draft_pad.py')
    defs=[('d15','目标模型'),('d_k1','起草 1 个'),('d_k3','起草 3 个')]
    add('ar11','独立草稿长度变化对六组请求的影响','13 7 11 11 11 10 10','输入 / 输出|并发|目标模型|起草 1 个|起草 3 个|1 个变化|3 个变化',
        [[f'{s} / {n}',r,fmt(v['a']),fmt(v['b']),fmt(u['b']),signedpct(v['gain']),signedpct(u['gain'])]for v,u in zip(pair('d15','d_k1'),pair('d15','d_k3'))for r,s,n,_ in [v['key']]],'d15 d_k1 d_k3 · regular')
    add('arpos11','单路短请求中独立草稿的提议量和各位置接收量','13 10 10 10 10 10 10','连续起草数|验证轮数|提议总量|第 1 位|第 2 位|第 3 位|每轮接收',
        [[k,s['steps'],s['draft'],*[s['pos'][j]if j<k else'—'for j in range(3)],fmt(s['per'],3)]for k in (1,3)for s in [accept('d_k'+str(k))]],'d_k1 d_k3 · regular · delta')
    tx=[('仅目标模型','tr_d'),('起草 1 个','tr_k1'),('起草 3 个','tr_k3'),('并行起草 4 个','tr_blk')]
    add('arclock11','全 Attention 对照模型单轮执行的设备耗时','16 8 11 13 11 10','计算方式|验证行数|主模型|采样及起草|其中起草|整轮',
        [[n,v['width'],fmt(v['m'],3),fmt(v['samp'],3),fmt(v['draft'],3)if v['draft']else'—',fmt(v['total'],3)]for n,t in tx for v in [timings(t)]],'tr_d tr_k1 tr_k3 tr_blk · steps_0 前四组报告请求的第 2 至 4 组')
    plot(d,'arstep11',[n for n,t in tx],{'主模型':[timings(t)['m']for n,t in tx],'采样等其余操作':[timings(t)['samp']-timings(t)['draft']for n,t in tx],'起草':[timings(t)['draft']for n,t in tx]},'设备时间（ms）','tr_d tr_k1 tr_k3 tr_blk · steps_0','stack',2.43)
    add('arstyles11','独立草稿在不同类型任务上的接收量与输出吞吐','14 10 11 11 12 12','请求内容|目标模型|起草 1 个|起草 3 个|每轮接收 1 步|每轮接收 3 步',
        [[lab,*[fmt(speed(t,i,'style'))for t,n in defs],*[fmt(accept(t,i,'style')['per'],3)for t,n in defs[1:]]]for i,lab in enumerate(stylelabels)],'d15 d_k1 d_k3 · style')
    plot(d,'arcost11',stylelabels,{'起草 1 个':[100*v['gain']for v in pair('d15','d_k1','style')],'起草 3 个':[100*v['gain']for v in pair('d15','d_k3','style')]},'输出吞吐变化（%）','d15 d_k1 d_k3 · style','bar',2.64,base=0,fmtvalue=1)
def mtp(d):
    add=d.add;tags=['s_b3','s_k1','s_k2','s_k3','s_k4']
    labs=['不使用预测头','1 个候选','2 个候选','3 个候选','4 个候选']
    add('mtp11','原生预测头候选数量与可用容量的关系','15 10 10 10 11 13','预测方式|模型（GiB）|块长|单路吞吐|八路吞吐|容量（token）',
        [[label,fmt(v['memory']),v['block'],fmt(speed(t)),fmt(speed(t,4)),v['size']]for label,t in zip(labs,tags)for v in [runner(t)]],'s_b3 s_k1 s_k2 s_k3 s_k4 · regular · service.log')
    add('mtppos11','主模型单路短请求中候选的连续接收情况','8 9 9 9 9 9 9 11','候选数|轮数|第 1 位|第 2 位|第 3 位|第 4 位|接收率|每轮接收',
        [[k,s['steps'],*[s['pos'][j]if j<k else'—'for j in range(4)],pct(s['rate'],1),fmt(s['per'],3)]for k,t in enumerate(tags)if k for s in [accept(t)]],'s_k1 s_k2 s_k3 s_k4 · regular · delta')
    plot(d,'mtpposfig11',['1','2','3','4'],{name:[100*accept(t)['reach'][i]for i in range(k)]+[np.nan]*(4-k)for k,(t,name)in enumerate(zip(tags,labs))if k},'本轮接收到该位置的比例（%）','s_k1 至 s_k4 · regular','line',2.58,xlabel='候选在块内的位置',limit=(0,100))
    add('mtpgroup11','代码请求在不同并发与候选数下的输出吞吐','9 12 10 10 10 10','并发|不使用预测头|1 个候选|2 个候选|3 个候选|4 个候选',
        [[b,*[fmt(speed(t,i,'group'))for t in tags]]for i,b in enumerate([1,2,4,8,16])],'s_b3 s_k1 s_k2 s_k3 s_k4 · group')
    heat(d,'mtpeffect11',labs[1:],['1 路','2 路','4 路','8 路','16 路'],[[100*r['gain']for r in pair(tags[0],t,'group')]for t in tags[1:]],'s_b3 至 s_k4 · group',dec=1,unit='%')
    add('mtpstyle11','输入类型对两步原生预测的影响','15 12 10 10 10 11','请求内容|原版吞吐|两步吞吐|首位命中|两位全中|每轮接收',
        [[label,fmt(speed('s_ref',i,'style')),fmt(speed('s_f2',i,'style')),pct(v['reach'][0]),pct(v['reach'][1]),fmt(v['per'],3)]for i,label in enumerate(stylelabels)for v in [accept('s_f2',i,'style')]],'s_ref s_f2 · style')
    add('mtpclock11','主模型每轮设备用时与候选生成开销','18 9 11 12 10 11','服务设置|计算行数|主模型|采样及起草|其中预测|整轮',
        [[lab,v['width'],fmt(v['m'],3),fmt(v['samp'],3),fmt(v['draft'],3)if v['draft']else'—',fmt(v['total'],3)]for lab,t in [('普通生成','tr_b2'),('两步预测','tr_m'),('投影合并与两步预测','tr_join')]for v in [timings(t)]],'tr_b2 tr_m tr_join · steps_0 第 2 至 4 组')
    r=rawrows('s_f2')[0];u=rawrows('s_ref')[0]
    def step(x):
        xx=[0];yy=[0];p=0
        for k,v in x['t']:
            if p>=32:break
            p+=k;xx.append(v);yy.append(p)
        return xx,yy
    fig,ax=plt.subplots(figsize=(7.35,2.62));frame(ax,'已收到的 token 数')
    for v,c,l in [(u,N,'原版服务'),(r,T,'启用两步预测')]:
        t,q=step(v);ax.step(t,q,where='post',color=c,label=l,lw=1.6);ax.scatter(t[1:],q[1:],s=11,color=c)
    ax.set_xlabel('从请求发出起的时间（ms）');ax.set_xlim(left=0);ax.set_ylim(0,35);legend(ax,['a','b'])
    writefig(d,'stream11',fig,'stairs',{'original':step(u),'mtp':step(r)},'s_ref s_f2 · regular · 第 1 批单路 128 / 128')
