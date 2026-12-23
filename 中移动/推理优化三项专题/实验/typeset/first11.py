from data import *
from plots import *
def opening(d):
    add=d.add
    lab=['单路短输入','单路中输入','单路长输入','四路','八路','单路长输出']
    ref='s_ref'
    add('base11','未改动的 vLLM 在不同请求长度和并发量下的表现','7 8 8 10 11 10 11','并发|输入|输出|TTFT（ms）|TPOT（ms）|整批耗时（s）|吞吐（token/s）',
        [[*loadkey(a[0])[:3],fmt(tt(ref,i)),fmt(tt(ref,i,metric='tpot')),fmt(mf(a,'sec'),3),fmt(speed(ref,i))]for i,a in enumerate(grouped(ref))],'s_ref/regular')
    plot(d,'split11',['128 / 128','512 / 128','2048 / 64','128 / 512'],{
        '等到首个 token':[mf(g,'ttft')/1e3 for g in (rawrows(ref,i)for i in [0,1,2,5])],
        '首个 token 至请求结束':[med((r['e2e']-r['ttft'])/1e3 for r in rawrows(ref,i))for i in [0,1,2,5]]},
        '时间（s）','s_ref/regular','stack',2.45,xlabel='单请求的输入 / 输出长度（token）')
    early=[('关闭图执行','g13','e13',0),('连续起草 3 个 token','d15','d_k3',0),('候选数从 3 增至 4','s_k3','s_k4',4),('合并两个输入投影','s_ref','s_pair2',0)]
    add('early11','四次局部改动对输出吞吐的影响','23 9 11 11 10','改动|并发|改动前|改动后|相对变化',
        [[name,batch(x,i)[0]['b'],fmt(speed(x,i)),fmt(speed(y,i)),signedpct(speed(y,i)/speed(x,i)-1)]for name,x,y,i in early],'g13 e13 d15 d_k3 s_k3 s_k4 s_ref s_pair2 · regular')
    add('platform11','性能对照的共同条件与单独设置','15 52','测试项目|实际设置',[
        ['计算设备','单张真武 810E，显存 96 GiB，各组在同一物理卡上依次运行'],
        ['软件环境','PyTorch 2.13.0，Triton 3.7.0，vLLM 的 PPU 适配包 0.33.0'],
        ['主模型','BF16 权重，64 层，48 层采用线性 Attention，16 层采用全 Attention'],
        ['常规请求','最大长度 8192，单次调度上限 4096 个 token，最多 16 条序列'],
        ['服务接口','同机 HTTP 流式接口，temperature 取 0，性能测试固定输出长度'],
        ['计时安排','每种负载预热 1 批，正式记录 5 批，采用各批吞吐中位数'],
        ['任务评分','C-Eval 验证集 1346 题，GSM8K 测试集 1319 题，允许自然结束']
        ],'inventory/platform.json · s_ref/runner.json · measure.py · quality.py')
    flow(d,'structure11',[
        ['加载阶段','校验索引和形状','筛选所需权重','生成层级计划','绑定设备参数'],
        ['请求进入','校验输入长度','调度 Prefill','选择执行图','返回首个 token'],
        ['连续生成','读取已确认状态','生成候选序列','主模型统一验证','提交连续前缀'],
        ['结果核验','收集流式响应','核对输出数量','按题复核答案','比较吞吐和精度']
        ],'checkpoint.py · host.py · cworker.py · measure.py · quality.py · block.py')
def io(d):
    add=d.add;inv=RAW/'inventory'
    h=jo(inv/'hybrid.json');b=jo(inv/'dense.json')
    q=rows('inventory','hybrid_tensors');r=rows('inventory','dense_tensors')
    a=[x for x in q if x['category']not in ('mtp','vision')]
    add('inventory11','同一权重包内各部分的存储规模','20 11 16 12','权重范围|张量数|有效字节数|占用（GiB）',
        [[name,sum(h['count'][i]for i in keys),v,fmt(v/2**30,4)]for name,keys in
         [('64 层主干',['decoder']),('输入嵌入',['embedding']),('输出矩阵',['output']),('最终归一化',['other']),('附加预测头',['mtp']),('视觉分支',['vision']),('标准文本路径',['decoder','embedding','output','other']),('全部权重',list(h['count']))]
         for v in [sum(h['volume'][i]for i in keys)]],'inventory/hybrid.json')
    def scanrow(label,v):
        data=v['parse_ms']
        return [label,len(v['shards']),v['tensors'],sum(x['header']for x in v['shards']),fmt(data[0],3),fmt(med(data[1:]),3)]
    add('scan11','分片索引与张量头部的解析开销','15 7 8 11 11 13','模型结构|文件数|张量数|头部（B）|首遍（ms）|复测（ms）',
        [scanrow('混合结构',h),scanrow('全 Attention',b)],'inventory/hybrid.json · inventory/dense.json')
    def role(x):return x['category']
    parts=group(q,lambda x:x['file'])
    nums=[str(i+1)for i in range(len(parts))]
    plot(d,'parts11',nums,{label:[sum(v['n']for v in x if v['category'] in kk)/2**30 for x in parts.values()] for label,kk in [('主干和归一化',['decoder','other']),('嵌入与输出',['embedding','output']),('预测头',['mtp']),('视觉分支',['vision'])]},'权重（GiB）','inventory/hybrid_tensors','stack',2.78,xlabel='分片序号')
    bad=jo(inv/'guard.json');a0={q['case']:q for q in bad}
    gl=[('可用输入',['clean'],'允许形成加载计划'),('文件定位',['bad_shard_name','absent_shard'],'拒绝缺失分片和越界路径'),('头部读取',['header_bound','short_header','duplicate_key'],'在读取张量前中止'),('索引归属',['index_entry','missing_tensor'],'报告索引和实际键不一致'),('数据区间',['gap','overlap','truncated','tail'],'报告空洞、重叠或文件截断'),('类型与长度',['type_shape','byte_length','total'],'定位字节数或类型错误'),('层数与并行度',['layers','nondivisible'],'拒绝层缺失或不整除的切分')]
    add('guard11','加载前检查对小型构造样本的判定','14 9 10 29','检查类别|样本数|运行次数|实际处理结果',
        [[name,len(names),sum(a0[k]['reps']for k in names),msg]for name,names,msg in gl],'inventory/guard.json · guard.py')
    assert sum(len(s)for l,s,r in gl)==len(bad)
    flows=[['原始读取','按张量定位','读取一段','同步传输','处理下一段'],['双缓冲读取','合并连续区间','填充空闲缓冲','发起异步传输','按事件交替复用'],['完整性检查','保留名称偏移','取首中尾样本','回读设备内容','逐次比较摘要']]
    flow(d,'staging11',flows,'checkpoint.py · readrun.py')
    lg={}
    for code in ['hybrid','dense']:
        lg[code]=group(selected('inventory','load_'+code),lambda x:(x['policy'],x['mb']))
    options=[('pageable','普通内存同步传输'),('tensor','按张量页锁定传输'),('joined','合并区间同步传输'),('double','合并区间双缓冲')]
    for code in lg:
        a=lg[code];assert all(len(x)==5 for x in a.values())
        assert len(set(x['verified']for x in flat(a.values())))==1
    add('transfer11','固定 64 MiB 分段上限时的权重读取和传输','19 8 10 10 10 11','方式|调用数|读取（s）|提交（s）|总计（s）|GB/s',
        [[l,g[0]['calls'],fmt(mf(g,'rd'),3),fmt(mf(g,'tx'),3),fmt(mf(g,'sec'),3),fmt(mf(g,'wall_gbs'),3)]for k,l in options for g in [lg['hybrid'][k,64]]],'inventory/load_hybrid')
    add('sizes11','双缓冲分段大小与两种模型的传输速度','11 11 10 12 10 12','分段（MiB）|缓冲（MiB）|调用数|主模型 GB/s|调用数|对照 GB/s',
        [[n,n*2,lg['hybrid']['double',n][0]['calls'],fmt(mf(lg['hybrid']['double',n],'wall_gbs'),3),lg['dense']['double',n][0]['calls'],fmt(mf(lg['dense']['double',n],'wall_gbs'),3)]for n in [4,16,64,128]],'inventory/load_hybrid · inventory/load_dense')
    plot(d,'sizesfig11',['4','16','64','128'],{lab:[mf(a['double',n],'rd') for n in (4,16,64,128)]for lab,a in zip(('混合结构','全 Attention 结构'),lg.values())},'主机读取时间（s）','inventory/load_hybrid · inventory/load_dense','line',2.39,xlabel='单个缓冲区容量（MiB）')
def graphs(d):
    add=d.add
    ts=['g13','e13','gw13'];gs=[runner(t)for t in ts]
    labels=['首次编译','Eager','复用编译结果']
    add('boot11','图执行设置对服务启动各阶段的影响','16 10 12 10 9 11','服务设置|读权重（s）|加载（s）|捕获（s）|就绪（s）|显存（GiB）',
        [[lab,fmt(x['read']),fmt(x['load']),int(x['capture']or 0),fmt(x['ready']),fmt(x['memory'])]for lab,x in zip(labels,gs)],'g13 e13 gw13 · runner.json 和 service.log')
    add('eager11','图执行与 Eager 在不同负载下的输出吞吐','12 10 10 10 12 12','输入 / 输出|并发|Eager|首次编译|复用后|Eager 变化',
        [[f'{s} / {n}',b,fmt(v['b']),fmt(v['a']),fmt(speed('gw13',i)),signedpct(v['gain'])]for i,v in enumerate(pair('g13','e13')) for b,s,n,_ in [v['key']]],'g13 e13 gw13 · regular')
    plot(d,'eagerfig11',['1 路\n128 / 128','1 路\n512 / 128','1 路\n2048 / 64','4 路\n128 / 128','8 路\n128 / 128','1 路\n128 / 512'],
        {lab:[tt(t,i,metric='tpot')for i in range(6)]for lab,t in zip(labels,ts)},'TPOT（ms）','g13 e13 gw13 · regular',height=2.52)
    a=rows('inventory','micro_norm')
    q={(x['m'],x['mode'],x['graph']):x for x in a}
    assert len(q)==80
    add('norm11','残差与 RMSNorm 在普通执行下的单次用时','8 10 10 10 10 14','行数|分步（μs）|折叠（μs）|融合（μs）|复用（μs）|复用后相对误差',
        [[m,*[fmt(q[m,name,False]['us'])for name in ['plain','fold','fused','reuse']],fmt(q[m,'reuse',False]['rel'],6)]for m in [1,8,32,128,512,2048,4096]],'inventory/micro_norm')
    add('reuse11','固定目标地址时的显存增量和图回放时间','8 12 11 12 11 11','行数|分步增量（MiB）|融合增量（MiB）|复用增量（MiB）|分步（μs）|复用（μs）',
        [[m,*[fmt(q[m,name,False]['peak']/2**20,3)for name in ['plain','fused','reuse']],*[fmt(q[m,name,True]['us'])for name in ['plain','reuse']]]for m in [1,8,32,128,512,2048,4096]],'inventory/micro_norm')
    ms=[1,2,4,8,16,32,128,512,2048,4096]
    plot(d,'foldfig11',list(map(str,ms)),{lab:[q[m,'plain',g]['us']/q[m,'reuse',g]['us']for m in ms]for lab,g in [('普通执行',False),('静态图回放',True)]},'相对分步实现的倍数','inventory/micro_norm','line',2.55,xlabel='输入行数',base=1)
    flow(d,'plan11',[
        ['权重与层序','按名称归层','分辨两类 Attention','合并同源投影','生成权重视图'],
        ['执行条件','读取实际行数','检查类型和布局','命中图或转常规路径','写回指定输出'],
        ['请求状态','分配物理块','更新位置与槽位','确认有效前缀','回收未采用候选']
    ],'checkpoint.py · cworker.py · workbench.py · timeworker.py')
def main():
    d=Ledger('11')
    opening(d);io(d);graphs(d);d.save()
if __name__=='__main__':main()
