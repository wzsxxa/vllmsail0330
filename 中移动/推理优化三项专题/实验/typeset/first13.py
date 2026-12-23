from data import *
from plots import *
from finalmetrics import labels,condition
def ranklog(t):
    log=(RAW/t/'service.log').read_text(errors='replace')
    r={n:(float(x),float(y))for n,x,y in re.findall(r'Worker_([^ ]+) pid=[^\n]*Model loading took ([0-9.]+) GiB memory and ([0-9.]+)',log)}
    if not r and len(tag(t)['cards'])==1:
        v=runner(t);r={'single':(v['memory'],v['load'])}
    assert len(r)==len(tag(t)['cards']),(t,r)
    return dict(sorted(r.items()))
def mems(t):return [v[0]for v in ranklog(t).values()]
def mibs(x):return x/2**20
def gibs(x):return x/2**30
def opening13(d):
    add=d.add
    configs=['s_ref','t_b45','q_ref','oct4'];k=[1,2,4,8]
    sets=[pair(configs[0],t)for t in configs]
    src=' '.join(configs)+' · runner.json · service.log · regular'
    add('scale13','原版 vLLM 增加 TP 卡数后同批请求的输出吞吐','8 11 11 11 11 13','卡数|模型占用|单路|四路|八路|八路每卡',
        [[a,fmt(max(mems(t))),*[fmt(speed(t,i))for i in (0,3,4)],fmt(speed(t,4)/a)]for a,t in zip(k,configs)],src)
    plot(d,'cost13',[f'{z} 卡'for z in k],{f'{j} 路':[100*speed(t,i)/speed(configs[0],i)/a for a,t in zip(k,configs)]for i,j in [(0,1),(3,4),(4,8)]},'每卡相对吞吐（%）',src,'line',2.63,limit=(0,108),xlabel='同一份模型参与 TP 的设备数')
    add('lat13','相同输入和输出长度下各组服务的客户端时延','8 15 15 15 15','卡数|单路 TTFT|八路 TTFT|单路 TPOT|八路 TPOT',
         [[a,*[fmt(tt(t,i,metric=m))for m in ('ttft','tpot')for i in (0,4)]]for a,t in zip(k,configs)],src)
    add('mistake13','卡数相同时改变切分或通信设置的结果','19 7 12 12 11','改动|卡数|调整前|调整后|八路变化',
        [[lab,n,fmt(q['a']),fmt(q['b']),signedpct(q['gain'])]for lab,n,x,y,j in [
          ('TP2 改为 PP2',2,'t_b67v','t_pp67',4),('TP4 改为 TP2 × PP2',4,'q_b12','q_pipe',4),('关闭定制归约',2,'c23','pc23',1)]
          for q in [pair(x,y,'strong' if j==1 else 'regular')[j]]],'t_b67v t_pp67 q_b12 q_pipe · regular · c23 pc23 · strong')
    add('terms13','多卡推理测量条件及各项试验的固定因素','16 50','条件|设置',[
        ['计算节点','单机真武 810E，每张卡 96 GiB，同一对照组固定物理卡和 rank 次序'],
        ['推理框架','厂商适配的 vLLM，安装包版本 0.33.0，PyTorch 2.13.0'],
        ['模型精度','BF16，正式对照保持检查点、词表、采样参数与最大序列长度一致'],
        ['调度参数','最大长度 8192，单次调度 4096 个 token，最多 16 条并行序列'],
        ['性能对照','同机流式 HTTP，固定输出，预热 1 批，统计随后 5 批吞吐中位数'],
        ['任务评分','C-Eval 验证集 1346 题和 GSM8K 测试集 1319 题，允许正常结束'],
        ['故障试验','局部引入可控延迟，独立测试副本排空、隔离、重新启动和恢复分流']
        ],'inventory/platform.json · host.py · measure.py · quality.py · late.py · recover.py')
    flow(d,'stack13',[
       ['装载阶段','检查点目录\n张量名称与形状','确定分层和切分轴\n识别复制的头','按 rank 装载\n校验参数'],
       ['模型执行','本地投影\n计算局部结果','组内归约\n流水段间传输','采样与验证\n更新已确认状态'],
       ['服务调度','请求长度及会话\n已分配的工作量','选择健康副本\n同组协同执行','流式交付\n记录请求完成时间'],
       ['故障定位','请求与副本编号\n进程组成员','按操作序号\n对齐各卡记录','识别慢卡或离线组\n隔离并核验恢复']
        ],'checkpoint.py · cworker.py · router.py · late.py · recover.py')
def tensor13(d):
    add=d.add;src='inventory/hybrid.json · hybrid_tensors.jsonl'
    obj=jo(RAW/'inventory/hybrid.json');rec=rows('inventory','hybrid_tensors');text=[v for v in rec if v['category']not in ('mtp','vision')]
    assert len(text)==851
    layers=[(0,'mlp.gate_proj','Gate','输出'),(0,'mlp.up_proj','Up','输出'),(0,'mlp.down_proj','Down','输入'),(3,'self_attn.q_proj','Q 及门控','输出'),(3,'self_attn.k_proj','K','按头'),(3,'self_attn.v_proj','V','按头'),(3,'self_attn.o_proj','O','输入'),(0,'linear_attn.in_proj_qkv','线性层 QKV','分段'),(0,'linear_attn.out_proj','线性层输出','输入')]
    def dims(l,k,n):
        r=next(x for x in text if x['layer']==l and x['name'].endswith(k+'.weight'));a,b=r['shape']
        if k.endswith(('down_proj','o_proj','out_proj')):b//=n
        elif k.endswith(('k_proj','v_proj')):a//=min(4,n)
        else:a//=n
        return f'{a} × {b}'
    add('shape13','两类 Attention 层和 FFN 的权重矩阵切分','13 8 13 13 13 13','权重|切分轴|完整形状|TP2|TP4|TP8',
        [[s,u,*[dims(l,k,n)for n in (1,2,4,8)]]for l,k,s,u in layers],src+' · layoutworker.py')
    add('act13','FFN 的局部计算量与归约之前的输出大小','7 11 12 14 13 13','卡数|中间宽度|每卡权重|每位置计算|单路输出|八路输出',
        [[p,17408//p,fmt(3*5120*17408*2/p/2**20),fmt(6*5120*17408/p/1e6),10,80]for p in (1,2,4,8)],src+' · 仅矩阵乘加，输出大小按隐藏宽度计算')
    flow(d,'jointshape13',[
        ['输入投影','输入复制到各卡\n宽度 5120','Gate 与 Up\n取相同中间区间','本地激活与乘法\n保留对应分片'],
        ['输出投影','取 Down 的列\n与中间区间一致','各卡局部结果\n宽度均为 5120','相同 token 归约\n进入残差计算'],
        ['组合权重','按语义找出\nQ、K 和 V 的区间','每段分别选择\n本卡负责的头','本地拼接\n进入注意力计算']
        ],'checkpoint.py · splitio.py · realmlp.py')
    plans=[v for v in obj['plans']if not v['rank']and not v['stage']and v['pp']==1]
    add('bytes13','按原文件切分的文本权重与实际模型加载占用','9 12 13 10 12 11','卡数|沿输出切分|沿输入切分|复制|合计|加载占用',
         [[v['tp'],*[fmt(mibs(v['breakdown'][x]))for x in ('output','input','replica')],fmt(mibs(v['logical'])),fmt(max(mems(t))*1024,1)]for t,v in zip(['s_ref','t_b45','q_ref'],plans)],src+' · s_ref t_b45 q_ref · service.log')
    add('seg13','TP2 时组合投影逐段取值和直接等分的差异','11 12 20 20','投影|全局行数|rank 0 正确取值|rank 1 正确取值',[
        ['Q',2048,'0 至 1023','1024 至 2047'],['K',2048,'2048 至 3071','3072 至 4095'],['V',6144,'4096 至 7167','7168 至 10239'],['逐段合计',10240,'三段共 5120 行','三段共 5120 行'],['直接等分',10240,'0 至 5119','5120 至 10239']
    ],src+' · splitio.py · in_proj_qkv.weight')
    pack=[];tags=['s_pair2','t_join45','q_join8','octm4'];seq=[1,2,4,8]
    for t,z in zip(tags,seq):
        rs=[jo(p)for p in (RAW/t).glob('pair_*.json')];a=flat(fields(rs,'records'))
        assert sorted(fields(rs,'rank'))==list(range(z))and len(a)==48*z
        assert all(x['status']=='pair'and x['aliases']for x in a)
        assert len({(q['left'],q['right'],q['padded']) for q in a})==1
        q=a[0];diff=q['padded']-q['left']-q['right']
        pack.append([z,q['left'],q['right'],diff,q['padded'],fmt(diff*5120*2*48/2**20),fmt(max(fields(rs,'sec'))*1e3)])
    add('pack13','各 rank 在 48 层中合并两个输入投影的实测开销','8 10 9 9 10 10 11','卡数|第一组|第二组|补齐行|合并行|附加空间|最慢耗时',pack,' '.join(tags)+' · pair_*.json')
    plot(d,'pad13',['单卡','TP2','TP4','TP8'],{'补齐部分占有效行的比例':[y[3]/(y[1]+y[2])*100 for y in pack]},'额外行比例（%）',' '.join(tags)+' · pair_*.json','bar',2.29,fmtvalue=2)
    p=pair('t_b45','t_pair45');q=pair('t_f45','t_join45')
    plot(d,'inc13',labels,{'逐个生成 token':[r['gain']*100 for r in p],'每步预测两个候选':[r['gain']*100 for r in q]},'吞吐增幅（%）','t_b45 t_pair45 t_f45 t_join45 · regular','bar',2.81)
    heat(d,'eight13',['Q','K','V'],['TP'+str(t)for t in (1,2,4,8)],[[heads/min(heads,p) for p in (1,2,4,8)]for heads in (24,4,4)],src,0,'',height=1.65)
def stages13(d):
    add=d.add
    tags=['pp24a','pp32a','pp34a','pp40a']
    src=' '.join(tags)+' · runner.json · service.log · strong · group'
    configs=[tag(t)['env']['VLLM_PP_LAYER_PARTITION'].replace(',',' / ')for t in tags]
    for t in tags[1:]:pair(tags[0],t,'strong');pair(tags[0],t,'group')
    add('ppduo13','双卡按层切分时前后两段的装载差异','12 10 10 10 13 12','层数分配|第一段|第二段|差值|KV Cache|服务就绪',
        [[k,*map(fmt,mems(t)),fmt(abs(mems(t)[1]-mems(t)[0])),runner(t)['size'],fmt(tag(t)['ready'])]for t,k in zip(tags,configs)],src)
    add('ppspeed13','双卡改变流水边界后不同并发量的生成速度','12 10 10 10 10 10','层数分配|单路|两路|四路|八路|十六路',
          [[k,*map(fmt,speeds(t,'group'))] for t,k in zip(tags,configs)],src)
    plot(d,'ppslow13',configs,{'单路':[speed(t,0,'strong')for t in tags],'八路':[speed(t,1,'strong')for t in tags]},'吞吐（token/s）',src,'bar',2.57,fmtvalue=2,xlabel='第一段 / 第二段的层数')
    plot(d,'ppdist13',configs,{'第一段':[mems(t)[0]for t in tags],'第二段':[mems(t)[1]for t in tags]},'每卡装载占用（GiB）',src,'bar',2.44,xlabel='第一段 / 第二段的层数')
    p=pair('t_b67v','t_pp67');q=pair('q_b12','q_pipe')
    add('pphyb13','对同一组请求使用层内并行或两段流水的对照','13 7 10 10 10 11 10','输入 / 输出|并发|TP2|PP2|TP4|混合并行|四卡变化',
        [[condition(x),x['key'][0],fmt(x['a']),fmt(x['b']),fmt(y['a']),fmt(y['b']),signedpct(y['gain'])]for x,y in zip(p,q)],'t_b67v t_pp67 q_b12 q_pipe · regular')
    jumbo=jo(RAW/'inventory/ppplan.json');cases=sorted(jumbo['cases'],key=lambda q:len(q['code']))
    labels={'dense235':'235B','experts355':'355B','experts671':'671B','experts1000':'1T'}
    cases=sorted(cases,key=lambda q:list(labels).index(q['code']))
    src='inventory/ppplan.json · largeplan.py · 各模型所有分片头'
    add('bigseg13','四组公开检查点各层参数量与首尾附加权重','9 8 10 10 10 10 9','规模|层数|最小层|最大层|首段附加|末段附加|合计',
        [[labels[x['code']],x['depth'],*[fmt(gibs(z)) for z in [min(x['layers']),max(x['layers']),x['first'],x['last'],x['total']]]]for x in cases],src)
    def peaks(x,k):
        y=x['mappings'][str(k)]
        return [max(map(gibs,y[s+'_bytes']))for s in ('even','dp')]
    add('storage13','等层分段和按字节调整边界时最重一段的容量','9 9 10 10 10 10 10','规模|总量下界|等分 8 段|调整 8 段|等分 16 段|调整 16 段|下界处分段',
        [[labels[x['code']],p,*[fmt(y)for k in (8,16)for y in peaks(x,k)],fmt(peaks(x,p)[1])]for x in cases for p in [math.ceil(gibs(x['total'])/(.84*96))]],src)
    ex=cases[2]['mappings']['8']
    plot(d,'cut13',[f'{i+1}'for i in range(8)],{'按层数等分':list(map(gibs,ex['even_bytes'])),'调整分界':list(map(gibs,ex['dp_bytes']))},'权重（GiB）',src,'bar',2.63,xlabel='流水段编号',base=80.64,ref='80.64 GiB')
    add('cutpoint13','八段配置中调整边界前后的各段层数','9 27 27','规模|按层数等分|按字节调整',
        [[labels[x['code']],*[' / '.join(map(str,np.diff([0,*x['mappings']['8'][key],x['depth']])))for key in ['even','dp']]]for x in cases],src)
