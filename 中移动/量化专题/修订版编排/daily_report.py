from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
from decimal import Decimal
import csv, json,re,os,math,unicodedata,hashlib,zipfile
D=Path(os.environ['ROOT'])/'实验'
out=Path('today')
out.mkdir(exist_ok=True)
tableinfo={x['key']:x for x in json.load(open('packedfont/inspect.json'))['items'] if x.get('key')}
def get(name):
    with (D/'derived'/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def js(name):
    return [json.loads(x)for x in (D/'results'/(name+'.jsonl')).read_text().splitlines()if x.startswith('{')]
def shape(r):return tuple(int(r[k])for k in ('B','input','output'))
def fmt(v,n=2):return f'{float(v):.{n}f}'.replace('-','−')
def pct(v,n=2,sign=False):
    y=round(100*float(v),n)
    return ('+' if y>0 and sign else '')+fmt(y if y else 0,n)+'%'
def plain(val):return str(val).replace('−','-')
reg=[(1,128,128),(4,128,128),(8,128,128),(1,512,128),(1,2048,64),(1,128,512)]
longs=[(1,n,64)for n in [8192,16384,32768]]
qb=get('qualification')
speed={(v['tag'],shape(v)):v for v in get('throughput')}
ds={(v['tag'],v['dataset']):v for v in get('score')}
qs={(v['tag'],shape(v)):v for v in qb}
stored={v['tag']:v for v in get('inventory')}
clock=defaultdict(list)
for r in get('rounds'):
    if int(r['repeat'])<0:continue
    clock[(r['tag'],shape(r))].append(int(r['B'])*int(r['output'])/float(r['sec']))
assert all(len(r)==5 for r in clock.values())and len(clock)==246
assert sum(int(r['B']) for r in get('rounds'))==2780
assert sum(int(r['B'])*int(r['output']) for r in get('rounds'))==386240
assert Counter(r['judgement'] for r in qb)=={'同时满足':61,'未同时满足':41,'独立对照':48}
for r in qb:
    t,b=r['tag'],r['ref'];s=shape(r)
    assert speed[t,s]['card']==speed[b,s]['card']==r['card']
    u=median(clock[b,s]);v=median(clock[t,s])
    for z,w in zip((u,v,v/u-1),('baseline','tps','gain')):assert math.isclose(z,float(r[w]),abs_tol=1e-12)
    check='独立对照'
    if r['gsm'] and r['ceval']:check='同时满足' if max(float(r['gsm']),float(r['ceval']))<.01 and v/u-1>=.2 else '未同时满足'
    assert check==r['judgement']
for r in ds.values():
    assert int(r['before'])+int(r['corrected'])-int(r['broken'])==int(r['after'])
    assert math.isclose(1-int(r['after'])/int(r['before']),float(r['loss']),abs_tol=1e-12)
    for l,p in [('before','ref'),('after','tag')]:
        a=js(r[p]+'/'+r['dataset'])
        assert len(a)==int(r['N']) and sum(x['hit']for x in a)==int(r[l])
def diffs(tag,sh=reg[:3]):return [pct(qs[tag,s]['gain'],3 if tag=='ref10b' else 2,True)for s in sh]
def pair_qa(tag):
    d=qs[tag,reg[0]]if (tag,reg[0])in qs else qs[tag,longs[0]]
    return [pct(d[k],3) if d[k] else '—'for k in ('ceval','gsm')]
def row(tag,sh,n=2):
    a=qs[tag,sh]
    return [fmt(a['baseline'],n),fmt(a['tps'],n),pct(a['gain'],2,True)]
def lat(tag,sh,metric='ttft',den=1,digits=1):
    u=qs[tag,sh]['ref']
    return ' → '.join(fmt(float(speed[k,sh][metric])/den,digits)for k in (u,tag))
def passed(t,ss=reg):
    a=[qs[t,s]['judgement']for s in ss]
    return '—' if '独立对照'in a else f"{a.count('同时满足')}/{len(a)}"
def countrow(tag,title):
    r=ds[tag,'ceval']
    return [title,r['before'],r['after'],r['corrected'],r['broken'],pct(r['loss'],3)]
def table(h,widths,arr,highlight=(),size=10.5,lh=22,left=(0,)):
    rows=[h.split('|')]+[[str(z) for z in x]for x in arr]
    assert all(len(row)==len(widths)for row in rows),(rows,widths)
    return dict(rows=rows,widths=widths,hl=highlight,size=size,lh=lh,left=left)
pages=[]
def page(title,lead,method,setup,baseline,result,tab,conclusion,sources):
    pages.append(dict(title=title,body=[lead,method,setup,baseline,result],tab=tab,end=conclusion,sources=sources))
def sums(tag):
    return ([str(s[0]),str(s[1]),str(s[2])]+row(tag,s,2 if tag=='both9' else 3)for s in (reg if tag=='both9' else longs))
short='both9'
page('真武 810E 量化推理实验汇报',
'今天完成了真武 810E 量化技术方案修订，复核了前期单卡实验的 150 组对照和 1230 轮计时，并在 CPU 上补测了尺度乘法顺序对 BF16 舍入的影响。方案和数据复核表已提交。',
'常规请求采用自适应 INT8 和 4 位 KV Cache 专用读写。单行用融合 GEMV，多行按投影选择整数 GEMM。长输入采用设备整数库和整段 Prefill。单路另测 INT4 权重。',
'主测 Qwen3.8-27B，使用单张 96 GiB 真武 810E，vLLM 和 SAIL 均为 0.33.0。固定并发和输入、输出长度，预热 1 轮后取 5 轮吞吐中位数。精度另测 C-Eval 1346 题和 GSM8K 1319 题。',
'对照服务的权重、激活和 KV Cache 均为 BF16。输入、输出各 128 个 token 时，单路吞吐为 37.84 token/s，八路为 191.18 token/s。另一次同卡对照中，常规 INT8 单路提速 50.47%，八路却慢了 8.46%。常规 INT4 的 C-Eval 相对损失达到 1.175%。',
'六档常规负载的吞吐提升 36.14% 至 52.35%。C-Eval 仍答对 1106 题，GSM8K 从 1264 题变为 1263 题。表中列出三档并发和三档长输入的同卡对照，吞吐单位为 token/s。',
table('负载|输入 / 输出 token|BF16|优化后|吞吐增幅',[16,28,18,18,20],[[b,'128 / 128']+row('both9',s) for b,s in zip(('单路','四路','八路'),reg)]+[['单路长输入',str(s[1])+' / 64']+row('n7',s,3)for s in longs],(3,6),10.6,23),
'常规和长输入配置分别在 6 档和 3 档负载达到实验目标，两套题集相对损失均低于 1%，吞吐提升均超过 20%。INT4 权重经通道缩放和尺度重估后，C-Eval 损失降到 0.542%，单路输入、输出各 128 个 token 时提速 44.06%，四路和八路仍慢于 BF16。',
'第十六章表 16-38、16-45、16-52　·　复核表「联合判定」「逐轮计时」')
page('直接量化后，哪些指标先出现问题',
'复核了五种常规量化方法，分别看权重、KV Cache 和两者组合时的精度与吞吐，确定影响部署的主要因素。',
'常规 INT8 按输出通道量化，常规 INT4 将每行相邻 64 个权重分为一组。混合权重方案只把 56 个门控与上投影合并矩阵改成 INT4，其余目标权重用 INT8。三者均保留 BF16 激活。',
'主测使用混合注意力模型，迁移对照使用全注意力模型 Qwen2.5-7B-Instruct。主测覆盖 256 个物理投影及 16 个全注意力层。常规服务长度上限和调度上限均为 4608 个 token，关闭前缀复用。本组固定输入和输出各 128 个 token。',
'这组 BF16 服务单路、四路和八路吞吐分别为 36.76、102.17 和 190.02 token/s，C-Eval 答对 1106 题。初始实验和最终部署用卡不同，下表只用初始实验的配套对照计算增幅。',
'五种配置都未能在三档并发下同时提速。常规 INT4 单路很快，但新增 52 道错题，只纠正了 39 道。只改 KV Cache 时，三档吞吐都下降。表中最后一列为 C-Eval 答对题数。',
table('测试配置|单路增幅|四路增幅|八路增幅|答对题数',[38,16,16,16,14],[[z]+diffs(t)+[ds[t,'ceval']['after']]for t,z in [('q810','常规 INT8 权重'),('q410','常规 INT4 权重'),('mix10','INT4 与 INT8 混合权重'),('rot10','仅 4 位 KV Cache'),('joint10','常规 INT8 和 4 位 KV Cache')]],(),10.2,22),
'常规 INT8、INT4 分别为目标权重节省 22.65 GiB 和 33.28 GiB。随后分别改进 INT4 精度和 INT8 多行计算效率，并单独验证 KV Cache 容量与读写用时。',
'第十六章表 16-1 至 16-4　·　复核表「服务时延」「题集评分」')
page('INT4 权重的精度修复与单路收益',
'核对了组长、峰值裁剪、通道缩放和尺度重估对同一批投影及完整题集的影响，确认哪一步真正减少了失分。',
'按输入通道的数值范围缩放权重，每 32 项一组。以校准输入各通道的均方值加权，交替更新整数编码和量化尺度，共做三轮。将同一列、两个输出行上的权重打包到一个字节中。',
'用四类输入各取 2048 个 token 做校准，另取每类 4096 个 token 做独立检验。先在 240 个逻辑矩阵上筛选方法，再对 256 个实际投影做重估。任务评分另用两套公开题集。',
'64 项分组使 C-Eval 少答对 13 题。缩短到 32 项后，投影误差下降，C-Eval 相对损失却增至 1.980%。将峰值统一裁至 90% 后，Q 投影误差从 7.19% 升至 7.47%。',
'固定 32 项分组时，256 个投影的平均输出误差从 8.20% 降到缩放后的 6.38%，再降到重估后的 5.96%。下表逐组列出 C-Eval 的实测结果，每行的 BF16 列均取该次配套评分。',
table('权重处理|BF16 答对|量化答对|纠正|失分|相对损失',[31,15,15,10,10,19],[countrow(t,n)for t,n in [('q410','每组 64 项'),('g32','每组 32 项'),('aware','64 项与通道缩放'),('fit4','32 项、缩放与重估'),('fit2','重估后换卡复测')]],(4,),10.4,22),
'重估方案在 GSM8K 上由 1266 题增至 1269 题。输入、输出各 128 个 token 时，单路吞吐由 36.75 提高到 52.94 token/s，增幅 44.06%。四路和八路却分别下降 46.80% 和 43.89%，该实现更适合单路生成。',
'第十六章表 16-8 至 16-13、16-48、16-52　·　复核表「权重误差」「尺度重估」')
page('自适应 INT8 如何兼顾单路和并发',
'通过单步 Decode 的 kernel 计时定位了两次速度回退。一是常规 INT8 在多路并发下变慢，二是启用多行整数计算后，首版实现又拖慢了单路。',
'权重统一存为 INT8。单行输入先独立缩放，再用融合 GEMV 完成反量化和点积，避免每个输出分块都重复缩放同一份输入。多行时，201 个投影使用整数 GEMM，其余 55 个保留 BF16 激活，其中有 46 个前馈下投影和 9 个线性注意力输出投影。',
'对 256 个投影分别试验 6 个缩放指数。校准时兼顾多行和单行误差，多行误差仍超过 3.5% 的投影保留浮点输入。服务测试固定输入、输出各 128 个 token，比较三档并发。',
'以门控与上投影为例，单行 BF16 需 156.3 μs，INT8 若先还原整张权重需要 427.7 μs，融合计算只需 87.3 μs。输入为 4 行时，同一类融合实现需 251.9 μs，慢于 BF16 的 185.6 μs。',
'首版多行计算解决了并发回退，但把缩放写在单行点积内部时，单路吞吐反而下降 9.24%。把缩放移到点积前，每个 Decode 步骤内的 kernel 累计用时从 28.634 ms 降到 16.352 ms。',
table('INT8 实现|单路增幅|四路增幅|八路增幅',[45,19,18,18],[[z]+diffs(t)for t,z in [('q810','激活全部保留 BF16'),('adapt','多行整数计算，单行点积内缩放'),('adapt2','多行整数计算，单行独立缩放'),('rep8','单行独立缩放方案换卡复测')]],(3,),10.3,23),
'逐投影校准并保留 55 个敏感投影的浮点输入后，多行平均输出误差从 7.18% 降至 1.79%。自适应 INT8 单独部署时，C-Eval 多答对 1 题，GSM8K 少答对 4 题，六档常规负载全部达到联合判定条件。',
'第十六章表 16-14 至 16-18　·　复核表「算子耗时」「激活校准」「联合判定」')
page('4 位 KV Cache 的编码和精度取舍',
'分别核对了 K 和 V 对 Attention 输出的影响，比较了旋转、码本、范数修正、分组和按层分配位宽的代价。',
'Q 和 K 采用相同的随机 Hadamard 旋转。K 用 4 位 Lloyd-Max 码本并修正范数，V 用每头一组的 4 位均匀量化。16 个全注意力层使用相同布局，48 个线性注意力层保留原有递推状态。',
'在 4 条独立检验序列中，每条取 32 个查询位置。固定 Q 和因果掩码，先只换 K，再只换 V，最后同时量化。以原始 Attention 输出为参照。按 32768 个 token、16 层、每层 4 个 KV 头核算存储，分组方案的尺度按 FP32 计。',
'BF16 下每个 token 每头占 1024 字节，共 2048 MiB。只将 K 对称量化为 4 位，首位一致率降至 78.30%。仅量化 V 时首位一致率为 100%，输出误差仍达 6.49%。',
'旋转后仅量化 K 时，增加范数修正将 Attention 输出误差从 4.57% 降至 3.78%。两者都量化时，16 层中有 15 层受益。下表在相同的检验输入下比较 K、V 的不同组合。',
table('编码方式|字节 / 头|16 层有效数据|输出误差',[44,15,23,18],[['BF16 K、V','1024','2048 MiB','参照'],['K、V 对称分组 4 位','288','576 MiB','9.20%'],['K 码本与范数修正，V 每头一组','262','524 MiB','8.61%'],['K 码本与范数修正，V 每头四组','274','548 MiB','6.66%']],(3,),10.2,22),
'服务采用 262 字节布局，兼容现有分页接口，有效数据量减少 74.4%。274 字节布局的局部误差更低，但需要改变跨头寻址。另将预算定为每头 400 字节，全层联合分配位宽后检验误差为 4.34%。这组对照使用了更大的预算。模型的任务精度见第 11 节。',
'第十六章表 16-19 至 16-27、图 16-19　·　复核表「Attention 误差」')
page('KV Cache 写入与分页 Attention 读取',
'核对了写入和读取的计时，检查跨页访问、负槽位、旋转方向及算子数值差异。',
'写入时把归一化、随机旋转、查表和打包放入同一个 kernel。读取时按页表定位一个字节内的两个编码，在 Attention 内完成反量化、加权求和和分段归并，省去整段历史的浮点副本。',
'写入试验共 400 组，覆盖 5 层、4 条序列、2 种页长和 10 种写入长度。计时取页长 128 时每档 20 组的中位数。单请求读取统一用 64 段，每档用 4 层、3 条序列共 12 组复核。',
'通用实现写入 1 个 token 需 24.94 μs。只替换旋转时，4 行输入的融合蝶形变换要 6.58 μs，略慢于稠密乘法的 6.38 μs。将旋转和后续编码合并才消除了多次中间读写。',
'表中均为设备侧计时，单位为 μs。读取包含 Q 旋转、分页 Attention 和归并。写入和读取分别与相同格式下的通用实现比较。',
table('测试操作|token 数|通用实现|专用实现|用时缩短',[28,16,18,18,20],[['写入','1','24.94','4.17','83.3%'],['写入','4096','204.43','61.19','70.1%']]+[['读取及 Attention',r[0],r[1],r[2],r[3]]for r in tableinfo['pairedtime']['rows'][1:]],(1,3),10.2,21),
'写入检查中，保护区和负槽位均未被误写。两种写法的 332943360 个有效 K 编码字节中有 2428 个不同，V 编码一致。固定读取算子后，最后一个位置的 Attention 输出相对差异最大为 0.511%。264 组单请求读取对照中，专用读取与通用读取的最大相对差异为 0.0143%。',
'第十六章表 16-28 至 16-31、图 16-21　·　复核表「KV Cache 写入」「KV Cache 读取」')
page('KV Cache 容量增长来自哪里',
'核对了实际页分配，拆开了权重压缩和 KV Cache 压缩的贡献。另用两张卡交换测试顺序，检查只改变 KV Cache 时的吞吐变化。',
'在同一张卡上分别测试权重量化、KV Cache 量化与联合量化。另选 4 个误差较大的全注意力层保留 BF16，修复后端选择和页跨度不兼容引起的两次启动故障，再比较容量。',
'长度上限为 4608 个 token。前五行在同卡测量，最后一行另配同卡对照，两组 BF16 容量相同。另固定重估后的 INT4 权重，只改 KV Cache 及其读写实现。',
'未量化服务留给 KV Cache 和递推状态的预算为 29.55 GiB，引擎报告容量为 315904 个 token。每头占用降至约四分之一后，递推状态仍会占用部分显存。',
'仅量化 KV Cache 后容量为原来的 1.79 倍。保留 4 层 BF16 可将 Attention 局部误差从 8.61% 降到 5.84%，但受统一页跨度和分组限制，实际容量只剩 67968 个 token。',
table('测试配置|预算 GiB|容量 token|相对倍数',[42,17,23,18],[[z,stored[t]['GiB'],stored[t]['tokens'],fmt(int(stored[t]['tokens'])/315904)+'×']for z,t in [('未量化 BF16','ref10'),('仅常规 INT8 权重','q810'),('仅常规 INT4 权重','q410'),('仅 4 位 KV Cache','rot10'),('常规 INT8 和 4 位 KV Cache','joint10'),('保留 4 层 BF16 KV Cache','probep')]],(4,5),10.1,21),
'固定重估后的 INT4 权重，两次测试的容量均由 635392 增至 1140940 个 token，增长 79.56%。两轮各六档吞吐变化的绝对值均小于 1%。该组实验中，压缩 KV Cache 的主要收益是容纳更多历史数据。',
'第十六章表 16-32 至 16-35　·　复核表「容量核算」「固定权重」「服务配置」')
page('自适应 INT8 与 4 位 KV Cache 联合部署',
'在六档常规请求下核对了联合部署的吞吐、TTFT、TPOT 和两套题集得分，比较了通用读写、只改读取、同时改读写三种实现。',
'256 个目标投影均用 INT8 权重，按实际输入行数选择 GEMV 或 GEMM。全部 16 个全注意力层采用 4 位 KV Cache，启用专用写入和成对读取，读取时直接在 Attention 内完成反量化。',
'每档输入和输出长度固定。并发组每个请求各输入和输出 128 个 token，另测单路短输入长输出、较长输入和 2048 个 token 的输入。完整计时包含排队、Prefill、Decode 和本机传输。',
'八路并发时，BF16 的 TTFT 为 725.3 ms，TPOT 为 36.42 ms，整批吞吐为 191.18 token/s。采用自适应 INT8 和 4 位 KV Cache 时，通用读写、专用读取两组分别比各自的同卡 BF16 快 39.45% 和 40.06%。',
'专用读写同时开启后，八路 TTFT 降至 552.1 ms，TPOT 降至 24.63 ms。下表的两列吞吐量均为 token/s，输入、输出为每个请求的 token 数。',
table('并发|输入|输出|BF16 吞吐|联合吞吐|吞吐增幅',[11,13,13,21,21,21],list(sums('both9')),(1,2,3),10.3,21,left=()),
'这一部署的引擎容量从 315904 增至 971366 个 token，约为原来的 3.07 倍。C-Eval 相对损失为 0.000%，GSM8K 为 0.079%。本组六档吞吐和两套题集得分均达到实验判定条件。',
'第十六章表 16-36 至 16-38、16-52　·　复核表「服务配置」「服务时延」「题集评分」')
page('长输入为何需要单独优化 Prefill',
'把长请求拆成首个 token 返回前后的两段时间，复核了分块、调度和分组激活对 32768 个 token 输入的影响。',
'先更换 KV Cache 读写，再调大矩阵的行列分块与归约步长。对 55 个敏感投影分别试验每行 2、4、8、16 组激活量化，并比较分段、整段两种 Prefill 调度。',
'每次只发 1 个请求，输入 8192、16384 或 32768 个 token，固定生成 64 个 token。分段调度每步最多处理 4608 个 token，整段上限为 32768。每组配同卡、同调度上限的 BF16 对照。',
'在首次分段试验中，最长请求的 BF16 用时为 17395.55 ms。吞吐提升 20% 至少要节省 2899.26 ms，而首个 token 后全部生成只用 1717.70 ms。即使省去这部分时间，TTFT 仍需缩短 1181.56 ms。',
'调整矩阵分块后，最长输入的吞吐增幅仍不足 20%。分组激活改善了部分敏感投影的误差，但 16 组下的下投影耗时达到 6.641 ms，已高于 BF16 的 6.560 ms。下表按输入 token 数列出端到端增幅。',
table('逐项对照|8192|16384|32768',[44,18,19,19],[[z]+diffs(t,longs)for t,z in [('xl2','通用读写，分段'),('xlboth','专用读写，分段'),('xltune','调整分块，分段'),('xlt3','调整分块，整段'),('gxl15','分组激活，分段'),('gxl9','分组激活，整段')]],(),10.4,21),
'分段配置在最长输入时提升 20.72%，缺少配套的完整题集评分。整段配置两项精度损失都低于 1%，但最长输入只提升 19.90%。两项结果来自不同配置，不能合并判定。',
'第十六章表 16-39 至 16-42　·　复核表「联合判定」「服务时延」')
page('设备整数库与长输入端到端性能',
'复核了设备整数库对 Prefill 的实际收益，并补做 CPU 数值试验，定位了两项量化尺度合并后 BF16 输出发生变化的原因。',
'符合形状要求的大矩阵调用设备整数库。整数点积先乘输入尺度，再乘权重尺度，最后转为 BF16。55 个敏感投影仍用浮点输入。最终测试采用整段 Prefill 和 4 位 KV Cache 专用读写。',
'设备侧覆盖 5 种投影形状、6 档行数。CPU 上将输入与权重峰值固定为 1，枚举 1 到 524288 的整数点积。服务侧的 3 档输入都固定生成 64 个 token，并在另一张卡上复测吞吐。',
'32768 行时，原融合实现的门控与上投影用时 63.67 ms。若先合并两个尺度，CPU 枚举中有 3 个点积在转成 BF16 后结果不同。例如点积为 187007 时，原顺序得到 11.625，合并后得到 11.5625。',
'恢复原乘法顺序后，与原融合算子逐元素核对了 30 组形状的 BF16 输出，结果全部一致。替换前后 30 对服务请求的输出摘要也相同。门控与上投影缩短到 47.13 ms。下表列出整段 Prefill 的吞吐量（token/s）和 TTFT（秒）。',
table('输入 token|BF16|优化后|吞吐增幅|TTFT 变化',[17,15,15,18,35],[[s[1]]+row('n7',s,3)+[lat('n7',s,'ttft',1000,3)]for s in longs],(3,),10.4,23,left=()),
'最长输入的 TTFT 缩短约 4.16 秒，换卡复测吞吐增幅为 35.70%。整段服务的 C-Eval、GSM8K 相对损失为 0.181%、0.474%。相比同样使用设备整数库的分段服务，整段调度使可分配给 KV Cache 和递推状态的显存预算减少 7.56 GiB。',
'第十六章表 16-43 至 16-45　·　复核表「长输入投影」「尺度舍入」「联合判定」')
page('题集精度与长上下文检索',
'逐题核对了常规联合量化、长输入联合量化和 INT4 权重三组结果。另查了同一问题在单请求与并发评测下的变化，以及工单状态在长文本中的检索结果。',
'按题号、输入和标准答案对齐，分别统计由错变对和由对变错的题数。相对损失按少答对的题数除以对应 BF16 的答对数计算。检索试验要求返回的状态编号逐字匹配。',
'C-Eval 52 个学科共 1346 题，并发 12，每题最多生成 8 个 token。GSM8K 共 1319 题，并发 16，每题最多生成 768 个 token。温度均为 0。工单位于表长的 5%、50% 和 95% 处。',
'常规服务的 BF16 在两套题集上分别答对 1106 题和 1264 题。长输入服务的配套 BF16 分别答对 1106 题和 1266 题。任务评分允许提前结束，性能计时另用固定的输入、输出长度。',
'常规联合服务在 C-Eval 上纠正 17 题，也新增 17 道错题。GSM8K 纠正 9 题，新增 10 道错题。表中正损失表示少答对，负值表示比 BF16 多答对。',
table('配置|C-Eval 答对变化|相对损失|GSM8K 答对变化|相对损失',[24,23,15,23,15],[[label]+sum(([r['before']+' → '+r['after'],pct(r['loss'],3)]for r in (ds[t,'ceval'],ds[t,'gsm'])),[])for t,label in [('both9','常规联合量化'),('n7','长输入联合量化'),('fit4','INT4 尺度重估'),('fit2','INT4 换卡复测')]],(1,2),9.9,23),
'改成逐题单请求后，常规联合服务分别答对 1111 和 1264 题，同轮 BF16 为 1108 和 1264 题。常规联合服务命中 72/72 道短表检索，长输入联合服务命中 36/36 道长表检索。该检索结果只覆盖指定字段的定位任务。',
'第十六章表 16-46 至 16-49　·　复核表「题集评分」「逐题变化」「单路评分」「工单检索」')
page('重复部署、算子复测和跨模型迁移',
'复核了权重打包、保存与回读、服务重启、算子重复执行和模型结构迁移。另从原始记录独立重算了服务吞吐和评分，核对汇报中的比较对象。',
'枚举 INT4 高低位的全部 225 种整数对，对第 3 层六类投影分别导出 INT8 和 INT4。重复部署时从已有通道统计重新转换。迁移到全注意力模型后，只接入形状已核实的前馈投影。',
'原模型先后两次以 BF16 完成六档请求。算子复测含 26 组、14353 条记录。迁移实验覆盖 28 层的 56 个前馈投影，保留原 Attention，输入和输出各 128 个 token，在迁移模型自身的 BF16 服务上取对照。',
'同卡两次 BF16 测速中，六档吞吐变化的绝对值最大为 0.164%。迁移模型原始投影占 10.623 GiB，单路吞吐为 123.73 token/s，八路为 724.58 token/s，C-Eval 答对 1028 题。',
'所有整数对正确拆回，12 份权重文件读回后的输出最大差为 0。重复转换的 256 个投影配置一致。算子复测的非计时字段全部一致，2245 项计时的相对偏差绝对值中位数为 0.22%。下表两列吞吐单位为 token/s。',
table('迁移模型|投影 GiB|单路吞吐|单路增幅|八路吞吐|C-Eval 答对',[17,16,16,16,16,19],[['BF16','10.623','123.73','参照','724.58','1028'],['INT8','5.314','161.43','+30.47%','564.89','1030'],['INT4','2.822','160.06','+29.37%','351.02','1010']],(),10.2,23),
'迁移后，INT8、INT4 的单路吞吐都提高了，八路均低于 BF16，INT4 的 C-Eval 相对损失为 1.751%。迁移实验只覆盖前馈投影，缺少 GSM8K 全量评分，未计入主模型联合达标结果。',
'第十六章表 16-12、16-50、16-51　·　复核表「算子复测」「服务配置」「联合判定」')
rnames=[('q810','常规 INT8'),('q410','常规 INT4，64 项'),('g32','INT4，32 项'),('mix10','INT4 与 INT8 混合'),('aware','INT4 通道缩放'),('fit4','INT4 尺度重估'),('fit2','INT4 重估复测'),('w4kv2','重估 INT4 与 K4/V4'),('rot10','仅量化 KV Cache'),('joint10','常规 INT8 与 K4/V4'),('adapt','INT8 点积内缩放'),('adapt2','自适应 INT8'),('rep8','自适应 INT8 复测'),('adkv13','联合量化，通用读写'),('f7','联合量化，专用读取'),('both9','联合量化，专用读写'),('repeat_w4kv2','固定权重，反序复测'),('d8','迁移模型 INT8'),('d4','迁移模型 INT4'),('ref10b','BF16 重启复测')]
lnames=[('xl2','通用读写，分段'),('xlboth','专用读写，分段'),('xltune','调整分块，分段'),('xlt3','调整分块，整段'),('gxl15','分组激活，分段'),('gxl9','分组激活，整段'),('n11','设备整数库，分段'),('n7','设备整数库，整段'),('n10','设备整数库，整段复测'),('xlp','保留 4 层 BF16') ]
assert len(set(qs))==150 and set(qs)=={(t,s)for ns,ss in [(rnames,reg),(lnames,longs)]for t,_ in ns for s in ss}
def appendix(title,a,tab,e,source):pages.append(dict(title=title,notes=a,tab=tab,end=e,sources=source))
appendix('常规负载的 120 组对照',
['每行列出 6 档服务吞吐增幅。A、B、C 的输入和输出各为 128 个 token，并发分别为 1、4、8。D、E、F 都是单路，输入和输出依次为 512 / 128、2048 / 64、128 / 512 个 token。','末列统计该行同时满足两套题集相对损失均低于 1%、吞吐增幅至少为 20% 的负载数。横线表示独立对照。联合量化各行采用自适应 INT8 和 4 位 KV Cache。'],
table('配置|A 单路|B 四路|C 八路|D 单路|E 单路|F 单路|通过',[27,10.8,10.8,10.8,10.8,10.8,10.8,8.2],[[label]+diffs(tag)+diffs(tag,reg[3:])+[passed(tag)]for tag,label in rnames],(6,12,16),9.05,20,left=(0,)),
'前 16 行的 96 组对照中，56 组同时满足条件。最后 4 行单列。反序复测以固定 INT4 权重和 BF16 KV Cache 为参照，迁移模型与自身 BF16 比较，重启复测与首次 BF16 比较。增幅根据未舍入数值计算。',
'实验记录 derived/qualification.csv　·　复核表「联合判定」「题集评分」')
appendix('长输入的 30 组对照',
['每组并发数为 1，输出固定为 64 个 token。表中三个输入长度对应吞吐量相对增幅。除最后一行外，均与同卡、同 Prefill 调度上限的 BF16 比较。','右侧两列为各部署在 C-Eval 和 GSM8K 上的相对损失。题集评分按原题输入独立完成。横线表示缺少该配置的配套评分，未借用其他运行的结果。'],
table('配置|8192|16384|32768|C-Eval|GSM8K|通过',[31,12,12,12,13,12,8],[[n]+diffs(t,longs)+pair_qa(t)+[passed(t,longs)]for t,n in lnames],(8,),9.4,23),
'最后一行固定 BF16 权重，比较部分全注意力层保留 BF16 KV Cache 与全部采用 4 位 KV Cache。整段设备整数库配置是这批长输入实验中完成两套评分并在三档均达到吞吐目标的配置。',
'实验记录 derived/qualification.csv、derived/rounds.csv　·　仓库提交 ad5a667')
pages[-1]['additional']=['14.1　全套试验如何计数','全套实验包含 246 组服务计时，每组 5 轮，合计 1230 轮、2780 个请求、386240 个输出 token。不同配置可以共用同一组 BF16 对照。配对后得到 120 组常规负载和 30 组长输入结果。','150 组中有 102 组同时具备两套评分与吞吐记录，61 组满足联合条件，41 组未同时满足。另有 48 组用于单项对照。同一配置覆盖多档负载，组数比例不能当作部署成功率。','14.2　证据范围','以上数据来自单卡实测和独立数值试验。实验对照使用配套引擎上的同卡服务。技术规范书对正式验收指定的集群、测试集和厂商官方引擎数据另有约定。']
labels=['今天做了什么','技术方案','实验 setup','Baseline 表现','我们的实验表现']
def asmd(i,p):
    a=[f"# {i}　{p['title']}"]
    if p.get('body'):
        for j,(label,v) in enumerate(zip(labels,p['body']),1):a+=[f'## {i}.{j}　{label}',v]
    else:a+=p['notes']
    tb=p['tab']['rows']
    table_md=['| '+' | '.join(r)+' |'for r in tb]
    table_md.insert(1,'| '+' | '.join([':---']+['---:']*(len(tb[0])-1))+' |')
    a+=['\n'.join(table_md),p['end']]
    for v in p.get('additional',[]):a+=[('## 'if re.match('14[.]',v)else'')+v]
    a+=['*'+p['sources']+'*']
    return '\n\n'.join(a)
def mdwrite():
    (out/'brief.md').write_text('\n\n'.join(asmd(i,p)for i,p in enumerate(pages,1))+'\n')
if __name__=='__main__':mdwrite()
