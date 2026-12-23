from qa import *
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name as col
import datetime
src=Path('packedfont')
items=json.loads((src/'inspect.json').read_text())['items']
it={r['key']:r for r in items}
def cites(*keys):return '、'.join(it[k]['label'] for k in keys)
def pages(keys):
    if keys==['repeatable']:return '67 / 68'
    return ' / '.join(str(i)for i in sorted({it[k]['p']for k in keys}))
tags=dict(zip(finaltags,[v[0]for v in it['decision']['rows'][1:]]))
tags.update({'d8':'全注意力模型 INT8','d4':'全注意力模型 INT4','ref10b':'未量化模型复测','repeat_w4kv2':'固定 INT4 后切换 KV Cache 复测','xl2':'通用读写，分段','xlboth':'专用读写，分段','xltune':'调整分块，分段','xlt3':'调整分块，整段','xlp':'保留 4 层 BF16 KV Cache','gxl15':'分组激活，分段','gxl9':'分组激活，整段','n11':'设备整数库，分段','n7':'设备整数库，整段','n10':'设备整数库，整段复测','padded':'保留 4 层 BF16 KV Cache','repeat_both9':'联合量化，换卡重新部署','base':'未量化对照'})
ms={'q810':'a8','q410':'w4','mix10':'mix','rot10':'rot','joint10':'joint'}
for k,v in ms.items():tags[v]=tags[k]
for k in ['q810','ref10','q410','ref14','ref11','ref15','ref10b','ref2','ref8','ref9','ref13','r7','xl0','xlbase','xlref4','xlb3','nref7','nref11','nref10','gref9','gref15','db','ref12','longbf']:
 tags.setdefault(k,'未量化对照')
tags.update({'longrot':'仅 4 位 KV Cache','longjoint':'常规 INT8 与 4 位 KV Cache','repeat_fit2':'重估 INT4 换卡复测','packed':'联合量化，专用读写','xlr':'长输入，4 位 KV Cache','pr0':'未量化对照','pr8':'常规 INT8 权重','pr4':'常规 INT4 权重','pr1':'单行点积内缩放','pr2':'独立输入缩放'})
def title(k):return tags.get(k,k)
def typed(x):return None if x in ('',None)else int(x)if x.isdigit()else float(x)
P='0.000%;-0.000%;0.000%';R='0.00%;-0.00%;0.00%';F='0.000';N='0';I='0.00';S='0.00000';A='0.000000000';G='0.0%'
def mathcell(f,v):return ('fx','='+f,v)
sheets=[]
score=csvs('score');clock=csvs('throughput');quals=csvs('qualification')
def setup(name,label,note,keys,filename,header,widths,fmt,arr,category=0,freeze=1):
    cols=header.split('|')
    assert len(cols)==len(widths)==len(fmt) and all(len(x)==len(cols)for x in arr),(name,len(cols),len(widths),len(fmt),len(arr[0]))
    sheets.append(dict(name=name,keys=keys,label=label,note=note,filename=filename,header=cols,widths=widths,fmt=fmt,rows=arr,cat=category,freeze=freeze))
def address(lst,key):
    return next(n for n,v in enumerate(lst,5)if all(v[k]==s for k,s in key.items()))
order=finaltags+['n7','n10','n11','xl2','xlboth','xltune','xlt3','gxl15','gxl9','d8','d4','xlp','repeat_w4kv2','ref10b']
qs=sorted(quals,key=lambda e:(order.index(e['tag']),e['input']!=e['output'],int(e['B']),int(e['input']),int(e['output'])))
arr=[]
for i,r in enumerate(qs,5):
    t=r['tag'];w=r['ref']
    j,k,m=[int(r[x])for x in ['B','input','output']]
    q={s:r[s]for s in ['B','input','output']}
    def ref_t(name,x):return mathcell("'服务时延'!G"+str(address(clock,dict(q,tag=name))),float(x))
    def loss(a,p,ds):
        if not r[p]:return None
        return mathcell("'题集评分'!L"+str(address(score,dict(tag=a,dataset=ds))),float(r[p]))
    arr.append([title(t),t,w,int(r['card']),j,k,m,ref_t(w,r['baseline']),ref_t(t,r['tps']),mathcell(f'I{i}/H{i}-1',float(r['gain'])),loss(t,'ceval','ceval'),loss(ms.get(t,t),'gsm','gsm'),mathcell(f'IF(COUNT(K{i}:L{i})<2,"独立对照",IF(AND(K{i}<1%,L{i}<1%,J{i}>=20%),"同时满足","未同时满足"))',r['judgement'])])
setup('联合判定','端到端吞吐与两套题集的联合判定','同一行对应一套配置和一种请求负载。两项相对损失均低于 1% 且吞吐增幅至少为 20% 时记为同时满足。评分不完整的对照不计入联合判定。',['initial','longperf','decision','workloads'],'derived/qualification.csv','测试配置|测试编号|对照编号|卡号|并发|输入 token|输出 token|对照 token/s|实测 token/s|吞吐增幅|C-Eval 损失|GSM8K 损失|判定',[33,18,18,8,8,12,12,14,14,13,14,14,17],[None,None,None,N,N,N,N,F,F,R,P,P,None],arr,0,2)
arr=[]
rounds=sorted(csvs('rounds'),key=lambda r:(r['tag'],int(r['B']),int(r['input']),int(r['output']),int(r['repeat'])))
def speedid(r):return tuple(r[i]for i in ['tag','B','input','output'])
block={speedid(r):i for i,r in enumerate(rounds,5) if int(r['repeat'])==0}
for r in clock:
    a=block[speedid(r)]
    assert all(speedid(o)==speedid(r)for o in rounds[a-5:a])
    arr.append([title(r['tag']),r['tag'],*[int(r[t])for t in ['card','B','input','output']],mathcell(f"MEDIAN('逐轮计时'!H{a}:H{a+4})",float(r['tps'])),*[float(r[t])for t in ['tps_min','tps_max','sec','ttft','tpot','e2e','p95']]])
setup('服务时延','整批吞吐和单请求时延','吞吐量与整批用时取五轮中位数。TTFT、TPOT 及完成时延按请求统计。P95 使用同档全部正式请求。',['service','longperf','checkspeed'],'derived/throughput.csv','配置|编号|卡号|并发|输入 token|输出 token|吞吐 token/s|最低 token/s|最高 token/s|整批用时 s|TTFT ms|TPOT ms|完成时延 ms|P95 ms',[31,19,8,8,12,12,15,15,15,13,13,13,16,13],[None,None,N,N,N,N,F,F,F,S,F,F,F,F],arr,0,2)
arr=[]
for i,r in enumerate(rounds,5):
    arr.append([r['tag'],*[int(r[t])for t in ['card','B','input','output']],int(r['repeat'])+1,float(r['sec']),mathcell(f'C{i}*E{i}/G{i}',float(r['tps'])),*[float(r[t])for t in ['ttft','tpot','e2e','p95']]])
setup('逐轮计时','正式请求的逐轮计时记录','正式轮次按 1 至 5 记录，不含预热。每轮吞吐量为并发数乘以输出 token 数后除以整批用时。',['criterion','checkspeed'],'derived/rounds.csv','编号|卡号|并发|输入 token|输出 token|轮次|整批用时 s|吞吐 token/s|TTFT ms|TPOT ms|完成时延 ms|P95 ms',[22,9,9,13,13,10,16,17,15,14,17,15],[None,N,N,N,N,N,A,S,F,F,F,F],arr)
arr=[]
for i,r in enumerate(score,5):
    arr.append([title(r['tag']),'C-Eval'if r['dataset']=='ceval'else 'GSM8K',r['tag'],r['ref'],*[int(r[k])for k in ['N','before','after','corrected','broken']],mathcell(f'F{i}/E{i}',float(r['base_accuracy'])),mathcell(f'G{i}/E{i}',float(r['accuracy'])),mathcell(f'1-G{i}/F{i}',float(r['loss'])),*[int(r[k])for k in ['invalid','truncated','card','ref_card']]])
setup('题集评分','C-Eval 与 GSM8K 的成对评分','纠正与失分按题号、输入和标准答案对齐。未提取与达上限可以重合。分数上升记作负损失。评分编号可与测速编号不同。',['wce','cexample','gsmres','decision'],'derived/score.csv','配置|题集|评分编号|对照编号|题数|原答对|现答对|纠正|失分|原正确率|现正确率|相对损失|未提取|达上限|测试卡|对照卡',[31,12,20,17,8,9,9,8,8,13,13,14,10,10,9,9],[None]*4+[N]*5+[R,R,P]+[N]*4,arr,0,2)
arr=[]
for i,r in enumerate(csvs('single'),5):
    arr.append(['C-Eval'if r['dataset']=='ceval'else'GSM8K',{'orig':'未量化模型','dual':'联合量化','four':'尺度重估 INT4 权重'}[r['variant']],*[int(r[k])for k in ['N','batch_correct','before','after','corrected','broken']],mathcell(f'1-F{i}/E{i}',float(r['loss'])),int(r['invalid']),int(r['truncated']),int(r['slack']),r['ref']])
setup('单路评分','单请求完整题集复测','单路相对损失以同题单路 BF16 答对数为分母。剩余题数表示若其他分数不变，仍可少答对多少题而保持相对损失低于 1%。',['serial'],'derived/single.csv','题集|配置|题数|并发答对|单路 BF16|单路答对|纠正|失分|单路损失|未提取|达上限|剩余题数|并发编号',[12,25,10,13,13,13,9,9,14,12,12,13,13],[None,None]+[N]*6+[P]+[N]*3+[None],arr,0,2)
arr=[]
for r in score:
    k=r['tag'];ds=r['dataset']
    if k not in ['both9','n7','q410','w4','fit4','fit2','w4kv2']:continue
    orig=raw(r['ref']+'/'+ds);after=raw(k+'/'+ds)
    for a,b in zip(orig,after):
        assert a['prompt']==b['prompt']and a['gold']==b['gold']
        changed='纠正'if not a['hit']and b['hit']else'失分'if a['hit']and not b['hit']else'均答对'if a['hit']else'均答错'
        if changed in ('均答对','均答错') and a['pred']==b['pred'] and not (ds=='gsm' and a['i']in [1,9,185,591]):continue
        arr.append(['C-Eval'if ds=='ceval'else'GSM8K',k,r['ref'],a.get('subject','数学推理'),a.get('id',a.get('i')),str(a['gold']),a['pred']or'未提取',b['pred']or'未提取',changed,*([None,None,None,None] if ds=='ceval'else[a['n'],b['n'],a['stop'],b['stop']])])
setup('逐题变化','具体答案及判分变化','列出主要配置答案不同的题目和正文引用的 GSM8K 样例。C-Eval 使用学科内 ID，GSM8K 从第 1 题开始。仅 GSM8K 记录生成长度和停止原因。',['criterion','cexample','gsm'],'results/各评分编号/ceval.jsonl 或 gsm.jsonl','题集|评分编号|对照编号|学科|题目 ID|正确答案|原答案|现答案|结果|原输出 token|现输出 token|原停止原因|现停止原因',[11,15,13,30,11,17,17,17,13,14,14,14,14],[None]*4+[N]+[None]*4+[N,N,None,None],arr,0,3)
arr=[]
for v in csvs('retrieval'):
    t=v['tag']
    arr.append([title(t),t,int(v['card']),int(v['lines']),int(v['pos'])/100,*[int(v[k])for k in ['minlen','maxlen','count','hit']],int(v['hit'])/int(v['count'])])
setup('工单检索','工单状态编号的精确匹配','目标位置按末行的零起始行号计算。常规组每个位置 8 题，长输入组每个位置 4 题。表内只记录检索命中，不参与公开题集的精度判定。',['ret'],'derived/retrieval.csv','配置|编号|卡号|工单行数|位置|最短输入 token|最长输入 token|题目数|命中数|命中率',[36,19,10,13,11,19,19,12,12,13],[None,None,N,N,'0%',N,N,N,N,R],arr,0,2)
arr=[]
for i,x in enumerate(csvs('kv_fixed'),5):
    arr.append([int(x['card']),'先 BF16'if x['card']=='2'else'先 4 位',x['base'],x['tag'],*[int(x[s])for s in ('B','input','output','cap0','cap1')],mathcell(f'I{i}/H{i}-1',float(x['increase'])),float(x['tps0']),float(x['tps1']),mathcell(f'L{i}/K{i}-1',float(x['gain']))])
setup('固定权重','固定 INT4 权重，仅替换 KV Cache 及其读写实现','对照与测试均为 32 项分组、通道缩放和三轮尺度重估后的 INT4 权重。吞吐与容量分别按本机 BF16 KV Cache 计算增幅。',['fixedkv'],'derived/kv_fixed.csv','卡号|测试顺序|BF16 编号|4 位编号|并发|输入 token|输出 token|原容量 token|现容量 token|容量增幅|原吞吐 token/s|现吞吐 token/s|吞吐增幅',[9,15,19,19,8,12,12,16,16,13,17,17,13],[N,None,None,None]+[N]*5+[R,F,F,R],arr,1,2)
arr=[]
for i,x in enumerate(csvs('cache'),5):
    o=obj(x['tag']+'/startup')
    arr.append([{'probe0':'未量化模型','probe4':'4 位 KV Cache','probep':'保留四层 BF16'}[x['tag']],x['tag'],o['kv_gib'],o['block'],int(x['length']),int(x['pool']),int(x['blocks']),mathcell(f'F{i}*E{i}/G{i}',int(x['reported'])),mathcell(f'H{i}/H$5',int(x['reported'])/315904),x['quota']])
setup('容量核算','从实际分配的管理块还原引擎容量','三个同卡实例均使用原始权重。容量按池中管理块数与单请求块数折算，未代入最大并发或实际吞吐。',['capacity','blockuse','stride'],'derived/cache.csv 及 results/各编号/allocation.json','KV Cache|编号|预算 GiB|块长 token|请求 token|池中块数|单请求块数|折算容量 token|相对倍数|分组块数',[23,13,13,13,13,13,14,18,12,37],[None,None,I,N,N,N,N,N,'0.00"×"',None],arr,1,2)
arr=[]
for r in csvs('inventory'):
    t=r['tag']
    arr.append([t,int(r['card']),r['state'],r['w'],'4 位'if r['kv'].startswith('turboquant')else r['kv'],r['protect']or'—',r['fast']or'—',*[typed(r[k]) for k in ('limit','budget','count','GiB','block','tokens')],r['tile']or'—',r['native']or'—',r['group_act']or'—'])
setup('服务配置','各服务实例的启动状态与实际分配','编号对应实验目录中同名子目录。两次启动失败保留原始状态。未记录或不适用的参数留空。最后三列中数值 1 表示已启用。',['capacity','settings','longservice'],'derived/inventory.csv','服务编号|卡号|启动状态|WQ|KV Cache|PROTECT|FASTKV|长度上限|调度上限|投影个数|预算 GiB|块长 token|容量 token|长输入分块|设备整数库|分组激活',[20,8,14,12,12,14,13,12,12,12,12,13,16,13,13,12],[None,N]+[None]*5+[N,N,N,I,N,N]+[None]*3,arr,1)
arr=[]
for e in raw('weight'):
 arr.append([e['i'],e['kind'],e['n'],e['k'],e['b'],e['g']or'全矩阵',e['clip'],e['alpha'],e['wl2'],e['yl2'],e['cos'],e['top'],e['bytes']])
setup('权重误差','逻辑投影的分组、裁剪与缩放试验','每种投影独立比较量化前后的权重和输出。组长等于输入宽度时为逐行量化。按层号、投影和分组长度筛选可定位单个矩阵。',['layerheat','groupcost','clip','scale4'],'results/weight.jsonl','层号|逻辑投影|输出宽度|输入宽度|位宽|组长|保留峰值|缩放指数|权重误差|输出误差|输出余弦|最大项位置一致|占用字节',[8,24,12,12,9,12,13,12,14,14,14,18,18],[N,None,N,N,N,N,R,I,P,P,S,P,N],arr,2,2)
arr=[]
for i,r in enumerate(raw('refit4'),5):
    arr.append([r['i'],r['name'],r['alpha'],r['raw'],r['before'],r['after'],mathcell(f'D{i}-E{i}',r['raw']-r['before']),mathcell(f'E{i}-F{i}',r['before']-r['after'])])
setup('尺度重估','INT4 每组 32 项时的逐投影误差','各项为输出相对误差。最右两列按前后两次误差相减计算，正数表示误差降低。所有投影使用相同检验输入。',['refit'],'results/refit4.jsonl','层号|物理投影|缩放指数|按组峰值|通道缩放后|重估后|缩放带来的降幅|重估带来的降幅',[10,33,13,15,16,15,20,20],[N,None,I,P,P,P,P,P],arr,2,2)
arr=[]
for _,g in itertools.groupby(raw('smooth'),lambda x:(x['i'],x['name'])):
 a=list(g);b=min(a,key=lambda v:v['fit8']+.25*v['fit16'])
 for x in a:
    flag='保留浮点输入'if b is x and b['fit8']>.035 else'采用整数 GEMM'if b is x else ''
    arr.append([x['i'],x['name'],x['alpha'],x['fit8'],x['fit16'],x['fit8']+.25*x['fit16'],x['eval8'],x['eval16'],flag])
setup('激活校准','INT8 权重下逐层选择激活精度','每个投影从 6 种候选中按多行误差加四分之一单行误差选择。若最优候选的多行校准误差超过 3.5%，该投影保留浮点输入，取消通道缩放。',['policytab','dispatchtable'],'results/smooth.jsonl','层号|物理投影|候选指数|校准多行误差|校准单行误差|校准得分|检验多行误差|检验单行误差|该投影采用的计算',[9,32,13,17,17,16,17,17,23],[N,None,I,P,P,P,P,P,None],arr,2,2)
arr=[]
for e in raw('micro'):
 arr.append([e['m'],e['n'],e['k'],e['bits'],e['g'],{'sep':'先还原权重','auto':'融合计算','bf':'未量化 BF16'}[e['mode']],e['us'],e['rel'],min(e['times']),max(e['times'])])
setup('算子耗时','单行和多行输入下的投影计时','按行数和矩阵形状筛选同一批输入。BF16 行为同组对照，位宽和分组表示该组测试对象。设备耗时为独立算子计时。',['singleop','shape_ratio','gridmm'],'results/micro.jsonl','输入行数|输出宽度|输入宽度|组内位宽|组长|计算方式|用时 μs|输出差异|最短 μs|最长 μs',[13,13,13,13,12,20,16,15,16,16],[N,N,N,N,N,None,F,P,F,F],arr,2)
arr=[]
for r in raw('kv'):
 if r['id']<4:continue
 tr={'raw':'原坐标','had':'普通 Hadamard','rht':'随机旋转 1222','r2':'随机旋转 421','r3':'随机旋转 1618'}[r['tr']]
 sm={'fp':'未量化','k8':'仅 K 8 位','u4':'仅 K 均匀 4 位','lm':'仅 K 码本','lmnc':'仅 K 码本与范数修正','v4sym':'仅 V 对称 4 位','v8sym':'仅 V 对称 8 位','all':'K 修正，V 每头一组','nonc':'K 未修正，V 每头一组','all64':'K 修正，V 每头四组','v256':'仅 V 每头一组','v128':'仅 V 每头两组','v64':'仅 V 每头四组','v32':'仅 V 每头八组'}.get(r['mode'],r['mode'].upper())
 arr.append([r['layer'],r['id'],tr,sm,r['mode'],*[r[k]for k in ['krel','vrel','lrel','top1','top8','kl','orel','p95']]])
setup('Attention 误差','K、V 编码方式与独立检验结果','每条记录来自一个全注意力层与一条独立序列。V 的分组方式及是否保留 K 的范数修正按编码方法区分。表中百分比均为层内指标。',['separate','normlen','vgroup','combo','nclayer'],'results/kv.jsonl 中序列 4 至 7','层号|序列|坐标|编码方法|试验名|K 误差|V 误差|得分误差|首位一致|前八重合|KL 散度|输出误差|逐头 P95',[8,8,21,26,12,13,13,13,13,13,14,13,13],[N,N,None,None,None,P,P,P,P,P,S,P,P],arr,2,2)
arr=[]
for r in raw('rotcheck'):
 arr.append([r['i'],r['j'],dict(plain='普通旋转',ok='随机旋转，方向正确',seed='Q 与 K 种子不一致',missing='未对 Q 做旋转',transpose='误用正变换恢复 K')[r['mode']],r['att'],r['k'],r['replay']])
setup('旋转方向','关闭量化后核对 Q、K 的旋转方向','各层分别检验直接计算以及先恢复 K 再计算的两种处理方式。按变换方式筛选可复核表中的误差。',['directions'],'results/rotcheck.jsonl','层号|序列|变换方式|直接计算误差|K 恢复误差|恢复后计算误差',[10,10,32,20,20,20],[N,N,None]+['0.0000%']*3,arr,2,2)
arr=[[r['n'],dict(mm='稠密乘法',staged='逐级计算',fused='融合蝶形变换')[r['name']],r['us'],min(r['times']),max(r['times']),r['rel']]for r in raw('rotcost')]
setup('旋转用时','三种旋转实现的设备计时','以稠密乘法为对照。每项列出设备用时中位数、最小值、最大值及与对照的输出差异。',['butter'],'results/rotcost.jsonl','向量行数|变换方式|中位数 μs|最短 μs|最长 μs|输出相对差异',[15,27,17,17,17,21],[N,None,F,F,F,'0.0000000%'],arr,2)
arr=[]
for i,r in enumerate(raw('writecheck'),5):
    arr.append([r[k]for k in ['i','j','p','n']]+['通过'if r[k]else'未通过'for k in ['guard','neg']]+[r[k]for k in ['kdiff','normdiff','vdiff','rel']]+[r.get('stock'),r.get('fused'),mathcell(f'1-L{i}/K{i}',1-r['fused']/r['stock']) if r.get('stock') else None])
setup('KV Cache 写入','专用写入的页边界检查与设备计时','保护区保持不变且负槽位未改写数据时，两项检查均通过。差异字节数按字段统计。仅对页长 128 的五种负载计时。',['writing','write'],'results/writecheck.jsonl','层号|序列|页长|写入 token|保护区|负槽位|K 码差异|范数差异|V 码差异|输出误差|通用 μs|专用 μs|用时缩短',[9,9,10,14,13,13,14,13,14,16,14,14,14],[N]*4+[None]*2+[N]*3+['0.00000%',F,F,R],arr,2,2)
arr=[]
for r in raw('paged'):
    arr.append([r[k] for k in ['p','n','seed','to_fp','fused_ref','sep_fused','k_rel','v_rel']]+['通过'if r['poison_equal'] else '未通过']+[r.get('f'+str(t))for t in [8,16,32,64,128]])
setup('分页误差','融合 Attention 在不同页长与历史长度下的误差及用时','计时列的数字为分段数，单位为 μs。未启用计时的行保留误差和越界检查。',['pagetest','pageerr','split'],'results/paged.jsonl','页长|历史长度|种子|对未量化输出|对量化参考|显式对融合|K 恢复差|V 恢复差|无效区检查|8 段|16 段|32 段|64 段|128 段',[10,14,10,17,15,15,14,14,15,12,12,12,12,12],[N]*3+[P]*5+[None]+[F]*5,arr,2,2)
arr=[]
for i,r in enumerate((r for r in raw('fastverify')if'paired'in r and 'id'in r),5):
    arr.append([r[k]for k in ['layer','id','p','n','rel','stock','paired']]+[mathcell(f'1-G{i}/F{i}',1-r['paired']/r['stock'])])
setup('KV Cache 读取','固定 64 段时的单请求 Attention 用时','每个历史长度包含 4 层与 3 条序列，共 12 个组合。表 16-31 分别取两列用时的中位数，再用这两个中位数计算降幅。',['pairedtime'],'results/fastverify.jsonl 中单请求计时项','层号|序列|页长|历史长度|输出误差|通用 μs|专用 μs|用时缩短',[11,11,12,16,19,18,18,16],[N]*4+['0.000000%',F,F,R],arr,2,2)
arr=[]
for i,r in enumerate(raw('vendor'),5):
    arr.append([r[k]for k in ['m','n','k']]+[r['fused']/1000,r['native']/1000,mathcell(f'1-E{i}/D{i}',1-r['native']/r['fused']),mathcell(f'A{i}*B{i}*4/2^30',r['m']*r['n']*4/2**30),'一致'if r['equal']else'有差异'])
setup('长输入投影','长输入下设备整数库与融合计算的对照','计时已由 μs 换算为 ms。临时张量按每个 INT32 输出元素 4 字节核算。测试逐个形状比较 BF16 输出。',['vendorheat','library'],'results/vendor.jsonl','输入行数|输出宽度|输入宽度|融合 ms|设备整数库 ms|用时缩短|临时张量 GiB|输出核对',[14,15,15,17,21,16,19,16],[N,N,N,S,S,R,F,None],arr,3,2)
roundrec=json.loads(Path('rounding.json').read_text())
arr=[[v[0],roundrec['input_scale'],roundrec['weight_scale'],*v[1:]]for v in roundrec['differences']]
setup('尺度舍入','两种尺度乘法顺序下 BF16 不一致的全部样例','输入与权重峰值均为 1，输入尺度用 FP32，权重尺度用 FP16。整数点积从 1 遍历到 524288，每次乘法后舍入到 FP32，最终转成 BF16。',['roundcase'],'独立 CPU 数值试验，条件见第 61 页','整数点积|输入尺度|权重尺度|原顺序 FP32|合并尺度 FP32|原顺序 BF16|合并尺度 BF16',[14,24,24,22,22,18,20],[N,'0.0000000000000000','0.0000000000000000',A,A,'0.0###','0.0###'],arr,3)
arr=[[r['test']]+[typed(r[k])for k in ['N','changed','timed','median','p95']]for r in csvs('operators')]
setup('算子复测','26 组算子复测的输出与计时差异','非计时字段按记录核对。同一行可以有多个计时项。对复测用时除以首次用时再减 1，取绝对值后统计中位数和 P95。',['repeatable'],'derived/operators.csv','算子试验|记录数|非计时字段有变化的记录|计时项数|计时偏差中位数|计时偏差 P95',[21,14,30,14,21,21],[None,N,N,N,P,P],arr,3)
def lookup(name,keycol,answercol,last,key,v):
    sheet="'"+name+"'!"
    return mathcell(f'INDEX({sheet}$'+answercol+'$5:$'+answercol+'$'+str(last)+',MATCH('+key+','+sheet+'$'+keycol+'$5:$'+keycol+'$'+str(last)+',0))',v)
def ext(sheet,headers,widths,fmt):
    sheet['header']+=headers
    sheet['widths']+=widths
    sheet['fmt']+=fmt
def xlkey(*coords):return '&"|"&'.join(coords)
# Include service settings explicitly in each key so that sorting a sheet does not affect matches.
main,speed,byround,accuracy=sheets[:4]
ext(byround,['负载与轮次编号'],[31],[None])
ext(accuracy,['评分与题集编号'],[28],[None])
ext(speed,['负载编号']+[f'第 {i} 轮' for i in range(1,6)],[29]+[13]*5,[None]+[F]*5)
ext(main,['GSM8K 评分编号'],[22],[None])
for i,a in enumerate(byround['rows'],5):
    a.append(mathcell(xlkey(*(c+str(i)for c in 'ACDEF')),'|'.join(str(a[i])for i in (0,2,3,4,5))))
for i,a in enumerate(accuracy['rows'],5):
    a.append(mathcell(xlkey('C'+str(i),'B'+str(i)),a[2]+'|'+a[1]))
for i,a in enumerate(speed['rows'],5):
    a.append(mathcell(xlkey(*(c+str(i)for c in 'BDEF')),'|'.join(str(a[i])for i in (1,3,4,5))))
    ix=block[speedid(clock[i-5])]-5
    for j in range(5):
        a.append(lookup('逐轮计时','M','H',len(rounds)+4,f'O{i}&"|{j+1}"',float(rounds[ix+j]['tps'])))
    a[6]=mathcell(f'MEDIAN(P{i}:T{i})',a[6][2])
speed['note']='吞吐与整批用时取五轮中位数。TTFT、TPOT 和完成时延按请求统计，P95 使用各档全部正式请求。最后五列为各轮吞吐量，单位为 token/s。'
for i,a in enumerate(main['rows'],5):
    a.append(ms.get(a[1],a[1])if a[11]else None)
    for j,c in ((7,'C'),(8,'B')):
        a[j]=lookup('服务时延','O','G',len(clock)+4,xlkey(*(c+str(i)for c in (c+'EFG'))),a[j][2])
    for j,c,ds in ((10,'B','C-Eval'),(11,'N','GSM8K')):
        if a[j]:
            a[j]=lookup('题集评分','Q','L',len(score)+4,f'{c}{i}&"|{ds}"',a[j][2])
for k in sheets:
    assert all(len(r)==len(k['header'])for r in k['rows'])
    if k['name']=='逐题变化':k['widths'][3]=45
    if k['name']=='容量核算':
        for i,a in enumerate(k['rows'],5):a[7]=mathcell(f'INT(F{i}*E{i}/G{i})',a[7][2])
    if k['name']=='服务配置':k['note']='编号对应 results 中同名子目录。两次启动失败保留原始状态。未记录或不适用的数值留空。最后三列中数值 1 表示已启用。'
    if k['name']=='联合判定':k['note']='两项相对损失均低于 1% 且吞吐增幅至少为 20% 时记为同时满足。缺少评分时单列为独立对照。C-Eval 按测试编号查分，GSM8K 的评分编号见末列。'
    if k['name']=='算子耗时':k['note']=k['note'].replace('BF16 行为同组对照','每组均以 BF16 结果为对照')
    if k['name']=='题集评分':k['note']=k['note'].replace('分数上升记作负损失','正确率上升时相对损失为负值')
    if k['name']=='KV Cache 读取':k['note']='每个历史长度包含 4 层与 3 条序列。两种实现的计时均为 64 段。表 16-31 取 12 次用时的中位数计算降幅。输出误差相对于通用实现的 32 段结果。'
    k['keys']=sorted(k['keys'],key=lambda j:it[j]['p'])
def render(filename):
    from functools import lru_cache
    book=xlsxwriter.Workbook(str(filename),{'strings_to_urls':False,'strings_to_formulas':False})
    book.set_properties(dict(title='第十六章  INT8、INT4 量化实验复核表',subject='量化适配与推理优化',author=''))
    def style(**kw):
        return book.add_format(dict({'font_name':'微软雅黑','font_size':10,'font_color':'#20384A','valign':'vcenter'},**kw))
    colors=['#145680','#087669','#305586','#78502B']
    navy='#143651'
    light='#EBF3F7'
    ink='#283F51'
    white='#FFFFFF'
    bar=style(bold=True,font_size=15,font_color=white,bg_color=navy,align='left',indent=1)
    explain=style(bg_color=light,font_color=navy,align='left',indent=1,text_wrap=True)
    loc=style(font_color='#4F6374',align='left',indent=1,bg_color='#F6F9FB',text_wrap=True,font_size=9)
    link=style(bold=True,font_color='#005B76',bg_color='#DAEDF0',align='center',font_size=9,underline=True)
    @lru_cache(None)
    def header(cat,fil=True):
        return style(bold=True,font_color=white,bg_color=colors[cat],text_wrap=True,align='center',font_size=9,bottom_color=white,bottom=1,right=1,right_color='#CCDDE5')
    @lru_cache(None)
    def cell(shade,num=None,side='center',islink=-1,em=False):
        kw=dict(align=side,bg_color=white if not shade else '#F1F6F8',bottom=1,bottom_color='#E4EBEF',font_color=ink,font_size=10)
        if num:kw.update(num_format=num)
        if side=='left':kw.update(indent=1,text_wrap=True)
        if islink>=0:kw.update(font_color=colors[islink],bold=True,underline=True)
        if em:kw.update(bold=True,font_color='#0B655E')
        return style(**kw)
    def skeleton(sh,color,n):
        sh.hide_gridlines(2)
        sh.set_tab_color(color)
        sh.set_landscape()
        sh.set_paper(8)
        sh.set_margins(.3,.3,.42,.53)
        sh.set_footer('&L第十六章    量化实验复核表&C&A&R第 &P 页',{'margin':.24})
        sh.set_zoom(85)
        sh.fit_to_pages(1,0)
        sh.repeat_rows(0,3)
        sh.center_horizontally()
        sh.set_row(0,35)
        sh.set_row(1,34)
        sh.set_row(2,28)
        sh.set_row(3,32)
    ix=book.add_worksheet('数据索引')
    skeleton(ix,navy,6)
    ix.fit_to_pages(1,1)
    ix.freeze_panes(4,1)
    for i,w in enumerate([22,21,45,10,48,44]):ix.set_column(i,i,w)
    ix.merge_range('A1:F1','第十六章    INT8、INT4 量化实验复核表',bar)
    ix.merge_range('A2:F2','从“联合判定”页筛选负载，查看同卡吞吐对照和两项精度损失。复核表 16-52 时，将输入和输出均设为 128 个 token，再按表内的 16 种配置核对。其余数据页可按实验编号、层号或输入规模筛选。',explain)
    ix.merge_range('A3:F3','点击数据页名称可跳转。页码对应技术方案修订版 PDF，路径相对于项目的“量化专题/实验”目录。记录数按页单独统计，同一组测量可能用于不同分析。',loc)
    for c,t in enumerate(['数据页','PDF 页码','相关图表及章节','记录数','核对内容','数据来源']):ix.write(3,c,t,header(0))
    for nr,k in enumerate(sheets,4):
        name=k['name'];data=k['rows'];h=k['header'];n=len(h);cat=k['cat'];lab=k['label'];fs=k['filename']
        citestr=cites(*k['keys'])
        ix.set_row(nr,34)
        ix.write_url(nr,0,f"internal:'{name}'!A1",cell(nr%2,None,'left',cat),name)
        for j,v in enumerate((pages(k['keys']),citestr,len(data),lab,fs),1):
            ix.write(nr,j,v,cell(nr%2,N if j==3 else None,'left'if j in [1,2,4,5]else'center'))
        sh=book.add_worksheet(name)
        skeleton(sh,colors[cat],n)
        sh.freeze_panes(4,k['freeze'])
        sh.autofilter(3,0,3+len(data),n-1)
        for j,w in enumerate(k['widths']):
            sh.set_column(j,j,max(w+1,10))
        sh.merge_range(0,0,0,n-1,f'{nr-3:02}    '+lab,bar)
        sh.merge_range(1,0,1,n-1,k['note'],explain)
        nav=0 if k['widths'][0]>=14 else 1
        if nav:sh.merge_range(2,0,2,1,'',link)
        sh.write_url(2,0,"internal:'数据索引'!A1",link,'返回索引')
        sh.merge_range(2,nav+1,2,n-1,'    ·    '.join(['PDF 第 '+pages(k['keys'])+' 页',citestr,fs]),loc)
        for j,v in enumerate(h):sh.write(3,j,v,header(cat))
        for i,vs in enumerate(data,4):
            sh.set_row(i,22 if name not in ['题集评分','联合判定','逐题变化','服务配置','工单检索','服务时延']else 26)
            for j,v in enumerate(vs):
                isfx=isinstance(v,tuple)
                u=v[2]if isfx else v
                side='left'if isinstance(u,str)and (k['widths'][j]>=21 or (j==0 and k['widths'][j]>=17))else'center'
                fmt=cell(i%2,k['fmt'][j],side,-1,(name=='联合判定'and j==9) or(name=='服务时延'and j==6))
                if isfx:sh.write_formula(i,j,v[1],fmt,u)
                elif v is None or v=='':sh.write_blank(i,j,None,fmt)
                else:sh.write(i,j,v,fmt)
        if name in ['联合判定','逐题变化','激活校准']:
            colid=['联合判定','逐题变化','激活校准'].index(name)
            mark=[12,8,8][colid]
            options=[('同时满足','未同时满足','独立对照'),('纠正','失分'),('采用整数 GEMM','保留浮点输入')][colid]
            for val,fg,bg in zip(options,['#08665E','#884511','#395675'],['#DCF1EC','#FDEAD9','#E1EAF3']):
                sh.conditional_format(4,mark,3+len(data),mark,{'type':'cell','criteria':'==','value':'"'+val+'"','format':book.add_format({'font_color':fg,'bg_color':bg,'bold':True})})
    book.close()
if __name__=='__main__':render(src/'records.xlsx')
