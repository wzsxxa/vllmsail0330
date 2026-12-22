from graph import *
from data import *
sys.path.insert(0,str(Path("../实验/scripts").resolve()))

def speedok(t,ext=False):
    f=R/t/'speed.jsonl'
    return f.exists() and len(rows(t+'/speed.jsonl'))==(18 if ext else 36)
def testok(t,kind):
    f=R/t/(kind+'.jsonl')
    return f.exists() and len(rows(t+'/'+kind+'.jsonl'))==(1346 if kind=='ceval' else 1319)
def xl(t,n,field='tps'):
    v=reportspeed(t)[(1,n,64)]
    assert len(v)==5
    return med(x[field] if field in ('tps','sec') else x['rows'][0][field] for x in v)
def summaries(t,base,kind):
    return compare(t,base,kind)if testok(t,kind)and testok(base,kind)else None
def section10():
    P(63,'把服务对照固定在同一份工作量上','client.speed、client.stream、ref10、ref10b。算子复测见 operators.csv 和 timings.csv。每档 5 个正式轮次，不复用前缀。')
    p('不同版本的自然回答长短不同。数学测试中，基线累计生成 279,735 个词元，直接四位权重版本生成 236,734 个。若只比较两次完成题集的总时间，后者少生成的 43,001 个词元也会被计入加速。为此，任务评分与性能计时分别运行。')
    sub('同一输入、同一输出长度、同一客户端')
    p('压力输入使用固定的词元编号序列，按请求号和轮次确定起点。温度为零，忽略提前结束标记。每轮由本机客户端同时发起一批请求，收到全部流式响应后结束计时。六档合计每个配置 80 个正式请求，固定输出 11,840 个词元。')
    tabular('高精度基线在量化试验前后的重复测量',['并发','输入','输出','首次吞吐','复测吞吐','相对变化'],[
        [b,f'{s:,}',n,f'{met("ref10",i):.3f}',f'{met("ref10b",i):.3f}',pct(gain('ref10b',i),3)]for i,(b,s,n)in enumerate(cases)
    ],[12,14,14,20,20,20])
    p('表内吞吐单位为 token/s。两轮之间依次完成八位权重、四位权重、四位缓存、权重与缓存联合以及混合位宽试验。六档的吞吐中位数相对变化均在 0.17% 以内。中文评测复测多答对 1 题，其中新增答对 3 题，新增答错 2 题。')
    import replay
    z=replay.stats(*replay.compare(replay.ev.ROOT/'replica',True))
    call(f'我们从检查点重新采集并运行了 {z["files"]} 组算子试验。{z["rows"]:,} 条记录除计时外的字段均一致。{z["timed"]:,} 个非空计时项逐一计算相对偏差绝对值，中位数为 {pct(z["median"])}，第 95 百分位为 {pct(z["p95"])}。单个算子的微小变化需要结合服务实测判断。')
    P(64,'长输入把性能瓶颈移到首词以前','xl0、xl2、xlbase、xlboth、xlref4、xltune、xlb3、xlt3、gxl15、gref15、gxl9、gref9。分组回放见 groupfit、groupmm、groupcheck。')
    p('输入 32,768、输出 64 个词元时，基线等到首词用了 15.61 秒。自适应八位投影与四位缓存将等待缩短至 13.94 秒，输出吞吐只提高 10.05%。加入专用读写后，后续词元的平均间隔从 28.17 ms 降至 22.06 ms，首词时间几乎没有变化。')
    names=[('八位投影与四位缓存','xl2','xl0'),('加入专用读写','xlboth','xlbase'),('调整大矩阵分块','xltune','xlref4'),('改为整段预填充','xlt3','xlb3'),('分组激活，分段','gxl15','gref15'),('分组激活，整段','gxl9','gref9')]
    ns=[8192,16384,32768]
    t=[]
    for label,test,base in names:
        if not speedok(test,True) or not speedok(base,True):continue
        t.append([label]+[pct(xl(test,n)/xl(base,n)-1)for n in ns]+[f'{xl(base,32768):.3f}',f'{xl(test,32768):.3f}'])
    tabular('三档输入下的输出吞吐增幅及最长一档绝对值',['实现组合','8,192','16,384','32,768','基线¹','实测¹'],t,[30,14,14,14,14,14],pt=9.3)
    note('¹ 最长档的吞吐，单位 token/s。每行是同卡同预算的独立对照。分段每次调度上限 4,608，整段为 32,768。前三行均分段。')
    sub('55 个保留浮点输入的投影中，有多少能转为整数计算')
    p(f'在 4,608 行的门控与上投影上，将整数计算块改为 128 × 128，每次归约 64 列，用时由 9.69 降至 8.88 ms。加入整段预填充后，最长档提速 19.39%，离目标仍差 {(xl("xlt3",32768,"sec")-xl("xlb3",32768,"sec")/1.20)*1e3:.1f} ms。我们回到校准时受保护的 55 个投影，检查行内极值对量化步长的影响。')
    p('我们把一行输入等分，每组独立量化。整数点积先恢复各自的输入尺度，汇总后再乘权重尺度。按原来的 3.5% 校准规则，分成 2、4、8、16 组分别有 14、30、44、52 个模块通过。16 组虽使检验误差降至 2.87%，下投影用时却达到 6.64 ms，已慢于原生 6.56 ms。')
    p('在 2、4、8 组中取首先满足条件的一档，分别有 14、16、14 个投影入选。只在输入达到 1,024 行时启用。复测 44 个投影，1,023 行到 1,024 行的平均输出误差从 2.02% 变为 3.38%。另 11 个投影保留浮点输入。')
    if len(t)==6:
        ce=summaries('gxl9','gref9','ceval');gs=summaries('gxl9','gref9','gsm')
        if ce and gs:
            call(f'最长档分组后，分段调度提速 20.72%，整段为 19.90%。整段版中文、数学损失为 {pct(ce["loss"],3)}、{pct(gs["loss"],3)}。我们保留原有的 55 个浮点输入投影，转而加速另外 201 个整数投影。')
    fp_groups()
    P(66,'并发提升后，首词与词元间隔如何变化','both9、ref9，单卡，均为输入 128、输出 128。TTFT、TPOT 和每请求完成时延按正式轮次内全部请求取中位数。')
    p('直接八位权重的单路输出吞吐提高 50.47%，八路却下降 8.46%。我们对通过校准的模块开启多行整数路径，同时使用随机旋转的四位键值缓存、范数修正与专用读写。以下称为联合读写版。')
    if speedok('ref9'):
        def timing(i,t):
            return [f'{met(t,i,"ttft"):.1f}',f'{met(t,i,"tpot"):.2f}',f'{met(t,i,"e2e")/1000:.3f}',f'{met(t,i):.2f}']
        tabular('同一实例参数下的请求时延与整批吞吐',['并发','版本','TTFT / ms','TPOT / ms','完成 / s','输出 token/s'],[
            [cases[i][0],('基线'if t=='ref9'else'联合读写')]+timing(i,t) for i in [0,3,4] for t in ['ref9','both9']
        ],[10,18,19,19,15,19],(1,))
        p(f'单路、四路和八路的整批输出吞吐分别提高 {pct(gain("both9",0,"ref9"))}、{pct(gain("both9",3,"ref9"))} 和 {pct(gain("both9",4,"ref9"))}。八路下，一次测量必须收到 1,024 个输出词元。某一路提前结束也要等其他流全部完成，避免以最快请求代表整批。')
        sub('时延改善发生在哪一段')
        def duration(t):return np.array([r['e2e']for q in reportspeed(t)[cases[4]]for r in q['rows']])
        p(f'八路时，首词等待中位数缩短了 {met("ref9",4,"ttft")-met("both9",4,"ttft"):.1f} ms。首词以后的平均词元间隔由 {met("ref9",4,"tpot"):.2f} ms 降至 {met("both9",4,"tpot"):.2f} ms。后者在每个请求中重复 127 次，构成主要收益。')
        call(f'八路共 40 个请求，完成时延第 95 百分位由 {np.quantile(duration("ref9"),.95)/1000:.3f} 秒降至 {np.quantile(duration("both9"),.95)/1000:.3f} 秒。这里使用固定批次和本机回环接口，未计入广域网接入时延。')
    P(67,'中文单项选择题揭示了四位权重的失分','C-Eval 验证集，52 科 1,346 题。零样本，并发 12，关闭思考模式，温度为零，最多生成 8 个词元。再部署见 repeat_both9。')
    p('中文基线答对 1,106 题。直接四位权重版少答对 13 题，正确率由 82.17% 降到 81.20%。若看绝对变化，仅下降约 0.97 个百分点。以基线答对数为分母，相对损失为 1.175%，超过 1% 门槛。')
    names=[('八位权重','q810'),('四位权重 G64','q410'),('混合权重','mix10'),('仅四位缓存','rot10'),('八位权重及四位缓存','joint10'),('高精度复测','ref10b')]
    tabular('同卡不同配置的逐题变化',['配置','纠正','失分','答对','正确率','相对损失'],[
        [name,v['pos'],v['neg'],v['score'],pct(v['score']/v['n']),pct(v['loss'],3)]for name,t in names for v in [compare(t,'ref10','ceval')]
    ],[30,11,11,12,17,19])
    note('纠正表示基线答错、本次答对。失分为相反方向。只接受去除首尾空白后唯一的 A、B、C 或 D。')
    sub('同样的净失分可能隐藏完全不同的答题变化')
    p('四位权重 G64 纠正了 39 题，同时丢掉原来答对的 52 题。混合权重将失分题数压到 22，但纠正题数也减少到 18。两组都出现过一次非标准格式输出，按同一规则计错。完整题号与答案可以按科目复核。')
    p('将四位组长缩至 32，独立同卡基线答对 1,111 题，量化版答对 1,089 题，相对损失 1.980%。加入通道缩放和三轮尺度重估后，另一组同卡对照由 1,107 题变为 1,101 题。纠正 25 题、失分 31 题，损失降至 0.542%。不同基线的净失分单独计算。')
    call('中文按题等权计分。联合读写版在另一张卡上用统计表重建，答对 1,104 题，主测为 1,106 题。相对主测有 10 题纠正、12 题失分。多次使用同一验证集，小幅得分变化没有证明泛化能力提升。')
    P(68,'多步数学题如何计入截断和格式错误','GSM8K 测试集，1,319 题。客户端并发 16，允许自然停止，最多生成 768 个词元，按最后一行数值评分。')
    p('多步推理中，某个词元的变化可能改变整条解题过程。模型也可能在写出末行前达到长度上限。我们分别记录输出长度、停止原因及数值提取结果，未完成的样本仍计入分母。')
    names=[('原始精度','base'),('八位权重','a8'),('四位权重 G64','w4'),('混合权重','mix'),('仅四位缓存','rot'),('八位权重及四位缓存','joint'),('自适应八位','adapt2')]
    def r67(name,t):
        a=compare(t,'base','gsm');q=rows(t+'/gsm.jsonl')
        return [name,a['score'],a['pos'],a['neg'],sum(x['pred']is None for x in q),sum(x['stop']=='length'for x in q),pct(a['loss'],3)]
    tabular('相同测试集上的答案与停止原因',['配置','答对','纠正','失分','未提取','达上限','相对损失'],[r67(*r)for r in names],[28,11,10,10,12,12,17],pt=9.3)
    note('评分参考使用 base。两列异常标记允许重合。质量运行使用相同型号的多张独立卡，各版本不以自然问答耗时计算速度增幅。')
    sub('末行规则如何影响统计')
    p('题目后附加统一的英文指令，要求简短列出步骤，最后一行以四个井号及数值结束。提取器允许正负号、千位分隔和小数，使用十进制数值相等判定。四位权重版本有 11 道没有提取到答案，10 道达到输出上限。')
    q=rows('w4/gsm.jsonl');a=rows('base/gsm.jsonl')
    lost=[r for r,b in zip(q,a)if b['hit']and not r['hit']]
    truncated=sum(x['stop']=='length'for x in lost)
    assert [q[184]['pred'],q[184]['stop'],a[184]['hit'],q[590]['stop'],a[590]['hit']]==[None,'length',True,'stop',True]
    p(f'四位权重丢掉的 {len(lost)} 题中，{truncated} 题达到上限，{len(lost)-truncated} 题正常结束但数值错误。第 185 题，基线用 {a[184]["n"]} 个词元给出 {a[184]["pred"]}，量化版生成 {q[184]["n"]} 个词元仍无可提取的答案。第 591 题，量化版在第 {q[590]["n"]} 个词元结束，答案由 {a[590]["pred"]} 变成 {q[590]["pred"]}。延长输出上限无法消除后一类错误。')
    p('这一版纠正了 15 题，净少答对 2 题。数学相对损失只有 0.158%，中文损失却达 1.175%。我们保留两项独立判定，避免用一套题的高分抵消另一套题的失分。')
    serial_scores()
    P(70,'将同一配置的精度和输出吞吐放在一起判定','各项均按未舍入值判定。联合读写版与对应基线均在第 9 号卡顺序完成，其他运行编号及逐轮数据见工作簿。')
    p('如果把四位权重的存储开销、八位权重的精度和整数算子的最快单点时间合在一起，就会得到一个实际无法部署的组合。表中每行固定一个完整配置，分别核对两套题的相对损失和同一输入条件下的输出吞吐。')
    sys.path.insert(0,str(Path('../实验/scripts').resolve()))
    import evidence
    rows68=[]
    tags=['q810','q410','mix10','fit4','fit2','w4kv2','rot10','joint10','rep8','adkv13','f7','both9']
    title68=['八位权重','四位直接 G64','混合权重','四位重估 G32','四位重估复测','四位重估与四位缓存','仅四位缓存','八位权重与四位缓存','自适应八位','自适应与四位缓存','联合专用读取','联合专用读写']
    for tag,lab in zip(tags,title68):
        for _,t,b,ce,cb,gs,gb in evidence.pairs:
            if t!=tag:continue
            a=summaries(ce,cb,'ceval');u=summaries(gs,gb,'gsm')
            if a and u and speedok(t) and speedok(b):
                gains=[gain(t,i,b)for i in [0,3,4]]
                count=sum(r>=.2 for r in gains) if max(a['loss'],u['loss'])<.01 else 0
                rows68.append([lab,pct(a['loss'],3),pct(u['loss'],3)]+[pct(h,2)for h in gains]+[str(count)+' / 3'])
    tabular('128 词元输入、128 词元输出下的联合判定',['配置','中文损失','数学损失','单路增幅','四路增幅','八路增幅','满足档数'],rows68,[24,13,13,13,13,13,11],pt=8.8)
    note('满足档数要求两套题各自的相对损失低于 1%，且该并发档吞吐增幅达到 20%。负值表示答对数增加。')
    if testok('ref9','gsm'):
        a=compare('both9','ref9','ceval');b=compare('both9','ref9','gsm')
        p(f'联合读写版在中文任务中答对 {a["score"]:,} 题，同卡基线为 {a["base"]:,} 题。数学任务答对 {b["score"]:,} 题，同卡基线为 {b["base"]:,} 题。单路输入为 512 和 2,048 个词元时，实测吞吐分别提高 {pct(gain("both9",1,"ref9"))} 和 {pct(gain("both9",2,"ref9"))}。')
    call('表内中文与数学分别使用 12、16 个客户端线程。单请求复核见上一页。长输入、结构迁移与采购方指定集群的运行条件不同，各自保留单独的结论。')

def fp_groups():
    P(65,'把整数点积与尺度恢复分开，长输入反而更快','biggest.jsonl、vendor.jsonl，kernel_match.csv。n11、n7、n10 分别与同卡基线对照，均保留 55 个浮点输入模块。')
    p('在单行解码中，展开全部权重会拖慢计算。长输入下，主要耗时转移到了矩阵乘法。我们让设备整数库先算出 INT32 点积，再用一个内核逐行、逐列恢复尺度。这样增加了一次中间结果的写入和读取，却能用上设备库更快的矩阵乘法。')
    v=rows('vendor.jsonl')
    labels=['门控与上投影','下投影','线性注意力输入','注意力输出','查询键值投影']
    tabular('32,768 行输入，包含激活量化和尺度恢复的用时',['投影','融合 ms','整数库 ms','耗时缩短','临时 GiB'],[
        [label,f'{x["fused"]/1000:.2f}',f'{x["native"]/1000:.2f}',pct(1-x['native']/x['fused']),f'{x["m"]*x["n"]*4/2**30:.3f}']for label,x in zip(labels,select(v,m=32768))
    ],[27,17,19,19,18],pt=9.4)
    sub('两次乘法的顺序也会改变输出')
    p('首版先把行尺度与列尺度相乘，再乘点积。五种形状均有元素与原版不同。改回先乘输入尺度再乘权重尺度后，六档行数、五种形状共 4,927,258,624 个 BF16 输出逐元素一致。最大临时量 4.25 GiB，按一个投影计算。')
    p('服务只在行数达到 1,024 且为 16 的倍数、形状与索引范围符合检查时使用该路径。小批量仍采用原分块方式，单路解码仍用融合点积。分段和整段调度各 15 次固定输入测试，替换前后 30 对输出摘要均一致。')
    if all(speedok(t,True)for t in ['n11','nref11','n7','nref7','n10','nref10']):
        r=lambda a,b:pct(xl(a,32768)/xl(b,32768)-1)
        p(f'最长一档分段调度的吞吐提高 {r("n11","nref11")}。整段调度时，首词等待由 {xl("nref7",32768,"ttft")/1000:.3f} 秒降至 {xl("n7",32768,"ttft")/1000:.3f} 秒，吞吐由 {xl("nref7",32768):.3f} 提高到 {xl("n7",32768):.3f} token/s，增幅 {r("n7","nref7")}。另一张卡上整段调度复测增幅为 {r("n10","nref10")}。')
        ce=summaries('n7','nref7','ceval');gs=summaries('n7','nref7','gsm')
        if ce and gs:
            h=sum(r['hit']for r in rows('n7/retrieval.jsonl'))
            call(f'整段配置独立评分，中文、数学分别答对 {ce["score"]:,} 和 {gs["score"]:,} 题，相对损失为 {pct(ce["loss"],3)} 和 {pct(gs["loss"],3)}。长表检索命中 {h} / 36。两套公开题集按原始长度输入，长表检索单独验证历史读取。')

def serial_scores():
    import integrity
    P(69,'同一时间只答一道题，结果怎样变化','solo 各组逐题记录、client.json、startup.json 与 single.csv。按实际题量汇总。')
    p('整数矩阵乘法与单行融合点积使用的输入精度不同。多请求同时解码时，输入行数随活跃请求增减。把并发评分直接解释为单路生成质量，会漏掉运行路径切换的影响。我们按原题序复测了高精度基线、联合读写版和四位重估版。')
    sub('逐题锁定设备和输入')
    p('以题目在文件中的顺序从零编号，按除以 8 的余数分组。每组在同一张物理卡上依次运行三种配置。每个实例的客户端只用一个线程，上题完成再提下一题。复核同时检查了输入摘要、参考答案以及服务日志采样的运行请求数。')
    z=integrity.serial(False)['single']
    lab={'orig':'高精度','dual':'联合读写','four':'四位重估'}
    if len(z)==6:
        tabular('完整题集的单请求复测及与并发计分的对照',['任务','版本','并发答对','单路答对','纠正','失分','单路损失'],[
            ['中文'if q['dataset']=='ceval'else'数学',lab[q['variant']],q['batch_correct'],q['after'],q['corrected'],q['broken'],pct(q['loss'],3)]for q in z
        ],[11,18,15,15,11,11,19],(1,),9.3)
        note('纠正、失分与损失相对本页单路高精度版计算。并发列分别取 ref9、both9、fit4。')
        a,b=select(z,variant='dual')
        p(f'联合读写版在中文题上纠正 {a["corrected"]} 题、失分 {a["broken"]} 题，在数学题上纠正 {b["corrected"]} 题、失分 {b["broken"]} 题。按严格低于 1% 的规则，两项相对于单路基线最多容许净少答对 {(a["before"]-1)//100} 和 {(b["before"]-1)//100} 题。')
        call('两套题均按原始题长输入，允许自然停止，触及上限的回答仍计入评分。并发与单路得分还受到设备及运行轮次的影响。表中结果用于判断单路质量，服务吞吐按固定工作量统计。')
