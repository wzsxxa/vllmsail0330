"""Six-page cross-chapter reading guide. Numbers, table IDs and page numbers follow the review ledgers."""
from browse import (Canvas, H, W, width, left, right, full, pdf, R, navy, ink, muted, teal, fog, white, mist, amber,
                    line, rgb, chapter, names, order)
from pathlib import Path
import json,math,collections,re,sys
blue=rgb('63819C')
rose=rgb('A0461D')
sand=rgb('FBF4EA')
fine=rgb('BADAD8')
wash=rgb('EEF3F7')
base=rgb('283F55')

def display(ch,proof=False):
    path=H/str(ch)
    d=json.loads((path/'ledger.json').read_bytes())
    proofname={11:'release',13:'r13',20:'r19'}[ch]
    folder=path/(proofname if proof else 'release')
    ins=json.loads((folder/'inspect.json').read_bytes())
    return {'tables':{k:v['rows']for k,v in d['tables'].items()},
            'site':{v['key']:(v['label'],v['p'])for v in ins['items']if v['kind'] in ('T','F')}}

class Brief(Canvas):
    def __init__(self,proof):
        super().__init__()
        self.d={k:display(k,proof) for k in [11,13,20]}
        self.proof=proof
        self.pressure_note=['原有容量能容纳 12 条请求，精简后时间略增。升到 13 路时，一条回答在第 112 个 token 后',
                            '曾停顿 18.21 s。16 路三批共 6 次抢占，精简装载后未再出现，整批吞吐提高 58.14%。']
        self.sixth_note=['按对象确认保留了原来通过的 64 次结果。只统计双方均主动保存并得分的 60 对，增幅为 103.01%。',
                         '按原判定只看演示文稿，增幅为 76.06%。换用较小模型后，三类应用合计的增幅为 51.30%。']
        self.headings=[]
        self.boxes=[]
        self.ch=None

    def row(self,key,index=1):
        return self.d[self.ch]['tables'][key][index]

    def label(self,y,s,no=1):
        p=self.p;seq=order[self.ch]+'.'+str((p%2)*2+no)
        self.text(p,left,y,seq,10.25,teal,True)
        self.text(p,left+40,y,s,13.4,navy,True,limit=width-40)

    def note(self,y,items,size=10.8,space=18.5,x=left,limit=width,color=ink):
        for i,s in enumerate(items):
            if s:self.text(self.p,x,y+i*space,s,size,color,limit=limit,lower=size*.9)

    def open(self,k,title,lead):
        p=len(self.headings);self.p=p;self.ch=k
        self.headings.append(title)
        self.panel(p,0,0,W,39,navy)
        self.panel(p,0,0,W,3,rgb('24B7AB'))
        self.text(p,left,25,'真武 810E    /    三项技术实测摘要',10,white,True)
        for target,q,x,w,s in [(0,11,273,78,'01  单卡优化'),(2,13,355,82,'02  多卡并行'),(4,20,442,103,'04  多模态 Agent')]:
            self.text(p,x,25,s,9.5,white if k==q else mist,True)
            if k==q:self.panel(p,x,36,w-20,3,rgb('42DDC7'))
            self.jump(p,x-6,5,w,28,target)
        self.text(p,left,67,chapter[k]+'    /    '+names[k],10.2,teal,True)
        self.text(p,right,67,'技术规范书 3.1.'+order[k][-1]+'、4.4.'+order[k][-1],10,muted,True,'right')
        self.text(p,left,102,title,21.1,navy,True,limit=width,lower=18.0)
        self.note(127,lead,11.4,19.4,color=base)
        self.rule(p,164)

    def close(self,keys,detail):
        p=self.p
        refs=[self.d[self.ch]['site'][k]for k in keys.split()]
        self.rule(p,746)
        self.text(p,left,765,detail,9.35,muted,limit=width)
        self.text(p,left,785,'查阅'+chapter[self.ch]+'     '+'     /     '.join(label+' 第 '+str(page)+' 页'for label,page in refs),
                  9.4,teal,True,limit=width)
        self.rule(p,798)
        self.text(p,left,817,'工程实测    /    本次对照采用所列设备与版本，未替代首次摸排及指定集群复测。',8.5,muted)
        self.text(p,right,817,f'{p+1:02d}   /   06',9.1,teal,True,'right')
        if p:self.jump(p,right-80,802,35,23,p-1)
        if p!=5:self.jump(p,right-37,802,35,23,p+1)

    def stripe(self,y,stats,uncertain=False):
        p=self.p;w=width/len(stats)
        self.panel(p,left,y,width,76,sand if uncertain else fog)
        av=amber if uncertain else teal
        for i,(count,desc)in enumerate(stats):
            x=left+w*i
            if i:self.panel(p,x,y+13,.6,49,line if uncertain else fine)
            self.text(p,x+w/2,y+32,count,16.7,av,True,'center',limit=w-16)
            self.text(p,x+w/2,y+57,desc,9.5,base,False,'center',limit=w-12)

    def rows(self,y,values,weights,key=None,warn=None,height=25):
        p=self.p
        weights=[w*width/sum(weights) for w in weights]
        for i,row in enumerate(values):
            assert len(row)==len(weights)
            if i==0:self.panel(p,left,y,width,height,navy)
            elif i%2:self.panel(p,left,y,width,height,wash)
            x=left
            for j,(w,s)in enumerate(zip(weights,row)):
                align='right' if j else'left'
                dark=rose if warn and (i,j)in warn else teal if key is not None and j==key else ink
                self.text(p,x+w-9 if j else x+9,y+height/2+3.65,str(s),10.05,white if i==0 else dark,
                          i==0 or j==key or j==0,align,limit=w-14,lower=8.4)
                x+=w
            y+=height
        self.rule(p,y)

    def bars(self,y,data,cap,suffix,key=False):
        p=self.p;track=279;start=left+66
        self.text(p,left,y,'输出吞吐（token/s）',9.6,muted,True)
        for x,txt,c in ((left+194,'原版 vLLM',blue),(left+287,'合并投影与两步预测',teal)):
            self.panel(p,x,y-7,12,7,c)
            self.text(p,x+18,y,txt,9.1,muted)
        self.text(p,right-3,y,'同卡增幅',9.2,muted,True,'right')
        for i,(desc,a,b,gain) in enumerate(data):
            y0=y+13+43*i
            self.text(p,left,y0+17,desc,10.8,ink,True)
            for j,(v,c)in enumerate(((a,blue),(b,teal))):
                w=track*float(v)/cap
                self.panel(p,start,y0+15*j,track,9,wash)
                self.panel(p,start,y0+15*j,w,9,c)
                self.text(p,start+track+44,y0+8.5+15*j,str(v),9.45,c,True,'right')
            self.text(p,right-3,y0+17,str(gain),12,teal,True,'right')
            self.rule(p,y0+33)
        self.text(p,left,y0+51,suffix,9.35,muted,limit=width)

    def first(self):
        self.open(11,'单卡生成一份报告，时间花在哪一步？',[
            '一次服务启动中，读取权重用了 8.19 s，直到能接收请求却等了 96.92 s。服务就绪后，',
            '一份长报告又要逐步生成。我们把启动、收到首个 token 和生成完毕分开计时。'])
        self.label(193,'同样长的输入，为什么要多等 10 秒？')
        self.note(218,[
            '输入固定为 128 个 token，把输出从 128 增到 512 个。原版 vLLM 的首次响应从 81.33 ms',
            '变为 80.29 ms，整条请求却从 3.392 s 延长到 13.414 s。增加的时间集中在 Decode。',
            '我们将读取同一输入的两次投影合并，再由原生预测头连续起草两个位置，一次交给主模型验证。'])
        q=self.row
        data=[(q('ablation11',i)[1]+' 路',q('ablation11',i)[2],q('ablation11',i)[5],q('ablation11',i)[6])for i in (1,4,5)]
        self.bars(286,data,340,'固定为 BF16，输入和输出各 128 个 token。图中为首组工单预热后 5 批的吞吐中位数。')
        self.label(473,'投影合并和两步预测，各自贡献了多少吞吐？',2)
        self.rows(490,[['八路并发','原版','只合并投影','只启用预测','两项合用'],
                 ['吞吐（token/s）',*q('ablation11',5)[2:6]]],[113,79,103,102,94],4)
        self.note(564,[
            '减少主模型的执行轮数带来了主要收益。投影合并在八路时又多提供 2.19 token/s，单路时',
            '两项合用为 59.73 token/s，略低于只启用预测的 60.19 token/s。两种改动的增幅无法直接相加。'])
        self.stripe(607,[('18 / 18','分组增幅达到 20%'),('89 / 90','单批增幅达到 20%'),('320 轮','另做相同请求的循环验证')])
        self.note(707,[
            '回答质量另按完整题集核对。C-Eval 两边均答对 1109 题，GSM8K 从 1264 题变为 1262 题。',
            '固定输出长度会截断部分解题过程。评分时允许模型按题目需要生成答案，再按题号逐一核对。'],10.45,17)
        self.close('base11 ablation11 switch11 fixed11','分组按三组不同工单和六种负载统计。每组对照使用相同物理卡、题面和服务入口。')

    def second(self):
        self.open(11,'服务正常返回，数学题为什么一分未得？',[
            '将低比特存储和预测直接组合后，所有请求都有返回，GSM8K 的 1319 道题却没有一题',
            '能提取出有效数值。分别关闭一项功能后，故障只在四位 KV Cache 与两步预测同时启用时重现。'])
        self.label(193,'从请求的第一个验证窗口检查历史长度')
        self.note(217,[
            '输入为 128 个 token 时，第一次验证包含一个已确认位置和两个候选。图捕获时的样例只有',
            '3 行。回放时也一直按这 3 行计算，历史内容没有被读取。四条不同长度的请求共回放 170 次，',
            '全部进入了这条错误分支。我们改成从设备上的实际请求边界逐行计算可见长度。'])
        self.rows(273,[['第一次验证','已确认位置','第一个候选','第二个候选'],
             ['原分支能读取的位置数','1','2','3'],['修正后的可见位置数','129','130','131']],[178,108,105,100],None,height=25.5)
        self.note(373,[
            '仍在同一请求内的行共用页号，但每行只读到自己的位置。未分配槽位和用于对齐的填充行',
            '单独屏蔽。我们检查了 600 组不同请求数、填充位置与空请求组合，随后恢复整套题集测试。'])
        self.label(430,'用原有判分程序重新完成两套题集',2)
        q=self.row
        self.rows(448,[['配置','C-Eval 答对','GSM8K 答对','数学题格式无效']]+[
            [label,*q('recover11',i)[1:4]]for label,i in [('不启用候选的 BF16 原版',1),('直接叠加预测与低比特',4),
               ('逐行计算可见长度',5),('回到发生故障的设备',6)]],[165,102,108,116],2,{(2,2)},height=24.6)
        self.note(595,[
            '这组检查单独使用了低比特路径。上一页的常规 BF16 对照始终使用原有精度。'])
        self.stripe(615,[('0 → 1260','首次修正后数学题答对数'),('1256','同卡复验答对数'),('19','同卡复验仍有格式无效')])
        self.note(714,['恢复了历史读取后，仍有部分答案与原版不同。逐题核对保留了每次失分和恢复，避免只看净变化。'],10.5,16)
        self.close('diag11 rowtrace11 rowtest11 recover11','低比特联用检查以 256 维、24 个查询头及对应的短查询布局为限。两套题集分别有 1346 题和 1319 题。')

    def third(self):
        self.open(13,'从四卡扩到八卡，为什么报告反而出得慢？',[
            '八路请求同时生成时，原版 vLLM 的每卡模型占用从 12.81 GiB 降至 6.45 GiB，',
            '整机输出吞吐却从 528.32 降到 491.32 token/s。单卡承担的计算减少了，跨卡协同仍要等待。'])
        self.label(193,'首个 token 提前 5 ms，之后每个位置多等 1.18 ms')
        self.note(218,[
            'TTFT 从 212.46 ms 缩短到 207.46 ms，随后每个 token 的平均间隔由 13.56 ms 增到 14.74 ms。',
            '一条 128 个 token 的回答还有 127 个间隔，合计多等约 150 ms。我们保留各自的并行度，',
            '在分片后检查投影区间并合并本地计算，用两步预测减少需要各卡共同执行的轮数。'])
        x=self.row('ablation13',5);y=self.row('wide13',5)
        self.bars(286,[['双卡',x[2],x[5],x[6]],['四卡',*y[2:5]],['八卡',*y[5:]]],900,
                  '八路并发，输入和输出各 128 个 token。每行均用同一组物理卡先后启动原版与优化服务。')
        self.label(473,'输入占用的时间变长以后，吞吐增幅还能达到 20% 吗？',2)
        self.note(498,[
            '首次对照的 54 组中位增幅均超过 20%。将客户端改成按块读流，再次测试时，双卡有一组',
            '降至 19.36%。这批请求输入 2048 个 token，只输出 64 个。预测减少的是后续生成轮次，',
            '输入处理时间越长，能节约的时间占比就越低。'])
        self.note(566,[
            '我们更换工单，轮换原版、两步和三步预测的启动顺序。相同长输入下，双卡两步预测仍有',
            '6 批未达到 20%。增加到三步后，24 批全部达到。代价是可用 KV Cache 容量下降。'])
        self.stripe(612,[('19.76%','两步最低分组增幅'),('26.63%','三步最低分组增幅'),('18 → 24','双卡长输入达标批数')])
        self.note(713,['单项通信试验和调度试验的收益均未叠加到上述结果中。每个吞吐值都来自客户端实际收到的完整输出。'],10.3)
        self.close('scale13 wide13 front13 hold13','首次对照按 3 种卡数、3 组输入和 6 类负载统计，270 对批次有 267 对达到 20%。轮换试验单列。')

    def fourth(self):
        self.open(13,'按层切分以后，显存究竟省在哪里？',[
            '我们逐份核对了 235B 检查点的 118 个权重分片。按每层参数量重新安排八个流水段后，',
            '最重一段预期从 56.76 降到 55.61 GiB，实机上却仍占 57.94 GiB。'])
        self.label(193,'分层时已经平衡了参数，装载时又多了两份矩阵')
        self.note(218,[
            '核对每段实际装入的参数，发现只有首段要把输入映射成向量，只有末段需要把输出映射回词表，',
            '中间段却也保留了这两份矩阵。每份约 1.16 GiB。两端权重独立，去掉非所属段的重复装载后，',
            '我们逐段检查实际参数。全网 94 层各出现一次，输入嵌入和输出头也各只有一份。'])
        vals=[['实际部署','装载峰值（GiB）','KV Cache 容量','八路吞吐','答对题数']]
        for desc,n in [('八段调层后',5),('八段再去重',7),('六段调层后',6),('六段再去重',8)]:
            vals.append([desc,self.row('real235',n)[3],self.row('real235',n)[6],*self.row('actual235',n)[4:]])
        self.rows(277,vals,[104,112,104,86,85],2,height=25)
        self.note(424,['容量按 token 计，短请求吞吐按 token/s 计。答题使用 C-Eval 的 1346 道题，单独判分。'],9.7,18,color=muted)
        self.label(465,'多出的 76032 个位置能否缩短排队时间？',2)
        self.note(490,[
            '六段流水的中间段各负责 16 层，每增加一个 token 要多占 32768 字节。节约的参数空间预计',
            '能多容纳 75968 个 token，实测多了 76032 个。按每条 8192 个位置计算，原来只能保留',
            '12 条满长请求。我们把输入固定为 7808 个 token，再生成 384 个，逐步提高并发。'])
        pressure=self.d[13]['tables'].get('pressure13')
        if pressure:
            self.rows(554,[['并发','原抢占','新抢占','原最迟首响','新最迟首响','原整批','新整批']]+[[q[0],*q[2:]]for q in pressure[1:]],
                      [50,60,60,88,88,72,73],6,{(1,6)},height=23.5)
            self.note(670,['抢占数为三批合计。最迟首响取各批最后收到首个 token 的请求，时间取三批中位数，单位为秒。'],9.4,color=muted)
            self.note(698,self.pressure_note,10.5,17)
        else:
            assert self.proof
            self.stripe(564,[('12 路','完整输入与输出'),('13 路','仅输入占用 101504 个位置'),('16 路','仅输入超过原有容量')])
        ids='real235 check235 actual235'+(' pressure13'if pressure else'')
        self.close(ids,'本页是大模型分段部署的容量验证。它与前页在相同卡数下核算的端到端吞吐分别测量。')

    def fifth(self):
        self.open(20,'长材料重复访问，哪些处理可以省去？',[
            '输入 32768 个 token 时，服务端约 15.94 s 开始返回内容，客户端却等了 23.53 s。',
            '我们分别核对了响应流读取、历史内容复用和资料截取三种开销。'])
        self.label(193,'接收方式改变了用户看到的时间')
        self.note(218,[
            '首行响应携带了输入 ID。长度从约 919 字节增加到 150846 字节后，逐字节读取拖慢了客户端。',
            '按块读取后，客户端首次响应从 23.533 降到 15.958 s，服务侧的两次读数只差 0.001 s。'])
        self.stripe(259,[('7.575 s','客户端少等的时间'),('24879 → 55978','2 GiB 池的估算容量（token）'),('24 → 0','正反序复验累计抢占次数')])
        self.note(359,[
            '单独检查 KV Cache 时，四位方式能保留更多历史。同批 33 条输入按正反顺序逐条提交，',
            '两种存储方式都能复现各自的 33 条序列。并发时，四位方式虽无抢占，换序后却只有 15 条',
            '逐 token 相同。仅凭抢占计数没有增加，无法判断答案能否原样复现。'])
        self.label(433,'资料只保留最相关的三段，遗漏了什么？',2)
        self.note(458,[
            'LongBench 的中文段落定位测试每题有 30 段资料。固定只送入排名靠前的三段，节省了大部分',
            '计算，但有 4 道题的正确段落被排除。我们按检索词数量、覆盖率和前两段的分数比决定输入范围。'])
        route=self.d[20]['tables']['route20']
        self.rows(497,[['输入范围','只取三段','保留全文','总输入 token','命中题数','总时长（s）']]+[[z[1],z[2],z[3],z[4],z[6],z[7]]for z in route[1:4]],
                  [103,68,68,93,69,90],4,{(2,4)},height=25.5)
        self.note(624,[
            '其中 20 题保留全文，比固定三段多用 31.17 s，找回了遗漏的 4 题。筛选条件参考了这批中文',
            '样本。原样应用到英文的 200 道题时，全都选了三段且命中。这两组只验证了单段定位。'])
        self.rule(self.p,663)
        self.note(688,[
            '多轮会话还要核对操作对象、版本和工具返回的先后。即使画面没有变化，过期结果也不能写入',
            '当前状态。前缀复用、压缩和资料筛选都单独测量，下一页的桌面任务只取实际交付耗时。'],10.6)
        self.close('wire20 play20 route20 events20','资料计时含整理、检索、编码和推理。KV Cache 抢占合计数覆盖正反顺序、逐条和并发共 132 次请求。')

    def sixth(self):
        self.open(20,'任务快了一倍，交付的文件变少了吗？',[
            '我们在 OSWorld 的 91 个办公文件任务上逐份复测。先确认双方都能完成哪些文件，',
            '再比较相同文件的全程时间。所有失败和中止仍计入通过次数统计的分母。'])
        self.label(193,'从一份表格追到三类应用')
        self.note(218,[
            '一项表格填空原来需要看三次画面。把已经确定的选择、填充和保存连续执行，耗时从 3.468 s',
            '降至 1.233 s。扩大到 Writer、Calc 和 Impress 后，缩短耗时的同时也丢掉了一些原能完成的任务。'])
        data=self.d[20]['tables']
        z=[['对照设置','原通过','新通过','共同数','原全程','新全程','速度增幅']]
        for code,title,before,after in [('speed91','交互及推理',65,59),('robust91','加检查与回退',64,68)]:
            q=data[code][3]
            z.append([title,before,after,q[1],*q[5:]])
        if not self.proof:
            v=data['scopeall20'][3]
            assert v[0]=='合计'
            z.append(['按对象确认',*v[1:6],v[-1]])
            u=data['transfermodel20'][3]
            assert u[0]=='合计'
            z.append(['更换模型',*u[2:]])
        self.rows(258,z,[106,59,59,59,64,64,80],6,{(1,2),(2,6),(4,6)},height=25.4)
        self.note(406,[
            '每行均含两轮共 182 对尝试。通过数计入全部尝试，全程仅统计同一轮双方均成功的任务。',
            '时间以秒计，包括准备、执行和独立文件判分。每行的两套服务使用相同模型。'],9.7,16,color=muted)
        self.label(461,'哪些操作可以少看一轮画面？',2)
        self.note(486,[
            '最初只比较双方都能完成的文件，全程速度提高了 131.28%，通过次数却少了 6 次。允许重新',
            '观察后，更多文件通过了，额外的推理又把全程增幅压到 87.41%。我们让执行端先检查页码和',
            '目标类型。修改明确的标题或文字时可直接执行，涉及删除、替换或对象编号时仍需查看对应页。'])
        if not self.proof:
            self.stripe(551,[(str(v[1])+' → '+str(v[2]),'按对象确认前后通过次数'),(str(v[3])+' 对','共同成功的尝试'),(v[-1],'共同任务全程速度增幅')])
            self.note(655,self.sixth_note,10.6,17.3)
        if not self.proof:
            lo,hi=data['sensitivity20'][1][2:4]
            self.note(697,[
                '将同一任务的两轮结果放在一起，对 91 个任务编号重复抽样 50000 次。主模型全程速度增幅的',
                f'95% 区间为 {lo} 至 {hi}，下限低于翻倍目标。隔离桌面通过受限工具操作真实办公软件。',
                '本次覆盖 368 项中的 91 项，未测完整虚拟机、浏览器和跨应用任务。'],10,16.8,color=rose)
        self.close('speed91 robust91 isolate20'+(' scopeall20'if self.proof else' scopeall20 transfermodel20'),
                   '目标按同等交付内容的完成速度提高 100% 比较，即总用时减半。三类应用和换模型结果分列于正文。')

    def save(self,path):
        doc=pdf.open()
        for i in range(6):doc.new_page(width=W,height=841.89)
        for method in (self.first,self.second,self.third,self.fourth,self.fifth,self.sixth):
            method()
        self.draw(doc)
        toc=[[1,n+'. '+names[k],p+1] for p,k,n in [(0,11,'01'),(2,13,'02'),(4,20,'04')]]
        doc.set_toc([item for i,topic in enumerate(toc) for item in (topic,[2,self.headings[2*i],2*i+1],[2,self.headings[2*i+1],2*i+2])],collapse=2)
        doc.set_metadata(dict(title='真武 810E 三项技术实测摘要',subject='单卡图优化、多卡推理、长上下文与多模态 Agent',author='研发项目组'))
        doc.save(str(path),deflate=True,garbage=4)
        doc.close()
        with pdf.open(str(path))as proof:
            for p in range(6):
                found=''.join(proof[p].get_text().split())
                for k,style,stuff in self.actions:
                    if k!=p or not style:continue
                    s=''.join(stuff[3].split())
                    assert s in found,(p,s[:50])
                assert len(proof[p].get_links())>=3
            print('摘要',len(proof),'页',len(self.links),'处跳转',Path(path).stat().st_size,'bytes')

if __name__=='__main__':
    Brief('--proof'in sys.argv).save(sys.argv[1])
