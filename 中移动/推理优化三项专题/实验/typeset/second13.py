from first13 import *
def split13(d):
    add=d.add
    specs=[('TP2','tp45'),('TP4','tp48'),('PP2','pp45')]
    names=['TP2','TP4','PP2'];paths={'direct':'先传后切','host':'先切后传','cached':'预存分片'}
    allrows=[];common=[];dest=[];trace={};jobs=[];comp=[]
    src='split/tp45 · split/tp48 · split/pp45 · rt*.jsonl · splitio.py'
    for lab,name in specs:
        rs=flat(jsons(p)for p in sorted((RAW/'split'/name).glob('rt*.jsonl')))
        assert all(x['part']==0 and x['equal']==(None if x['code']=='prebuild'else True)for x in rs)
        for i,a in group(rs,lambda r:r['worker']).items():
            assert len(a)==19 and len({v['sample_hash']for v in a if v['equal']})==1
        first=[r for r in rs if r['rep']==-1 and r['code']=='direct'];dist=[r for r in rs if r['code']=='prebuild']
        total=lambda z:max(fields(z,'stop'))-min(fields(z,'start'))
        for v in (first if lab=='PP2'else [first[0]]):
            dest.append([lab,v['worker']if lab=='PP2'else '各卡',v['ntensors'],v['nfiles'],fmt(gibs(v['input_bytes']),3),fmt(gibs(v['local_bytes']),3),fmt(v['local_bytes']/v['input_bytes']*100,2)+'%'])
        vals=[];extra=[]
        for code,label in paths.items():
            rows_=[r for r in rs if r['rep']>=0 and r['code']==code]
            ag=[z for rep,z in sorted(group(rows_,lambda r:r['rep']).items())]
            assert len(ag)==5 and all(len(z)==len(first)for z in ag)
            times=list(map(total,ag));trace[lab,code]=times
            tr=gibs(sumf(ag[0],'transfer'));cons=[sumf(x,'cpu')for x in ag]
            tag=med(times);vals.append(tag)
            extra.append([lab,label,fmt(tr,2),fmt(max(fields(rows_,'peak_extra'))/2**20,1),fmt(med(cons)),fmt(tag,3),fmt(max(times),3)])
            if code=='direct':assert max(fields(rows_,'peak_extra'))==2426*2**20
            assert not sumf(rows_,'read')
        common.append([lab,len(rs)-len(dist),len(rs)-len(dist),len(first)*15,fmt(gibs(sumf(first,'local_bytes')),3),fmt(total(dist),3),fmt(gibs(sumf(dist,'write')),3)])
        allrows+=extra
        comp.append([lab,*[fmt(y,3)for y in vals],signedpct(vals[1]/vals[0]-1),signedpct(vals[2]/vals[1]-1)])
        trace[lab,'prep']=total(dist)
        jobs.append([lab,*[fmt(1000*(max(fields(z,'start'))-min(fields(z,'start'))),2)for z in (first,dist)]])
    add('ranges13','按张量或整层归属确定每张卡的读取范围','8 8 8 8 13 13 10','方式|位置|张量数|文件数|原参数量|本地参数量|保留比例',dest,src)
    add('split13','三条分片路径从开始处理到最后一张卡完成的耗时','8 12 12 12 12 13','方式|先传后切|先切后传|预存分片|先切耗时变化|预存相对先切',comp,src)
    add('splitcost13','分片和传输阶段的设备临时空间与主机开销','7 12 10 10 10 10 10','切分|路径|总传输|临时峰值|CPU 秒|中位耗时|最慢一轮',allrows,src)
    add('check13','各卡缓冲区校验及首次制作本地连续分片的成本','8 10 10 10 11 11 11','切分|全部校验|通过|正式校验|本地总量|制作耗时|落盘写入',common,src)
    plot(d,'transport13',names,{label:[float(next(x[2]for x in allrows if x[:2]==[n,label]))for n in names]for label in ['先传后切','先切后传']},'各卡合计传输量（GiB）',src,'bar',2.48,fmtvalue=2)
    plot(d,'splitcurve13',[str(i)for i in range(1,6)],{lab:trace['TP4',code]for code,lab in paths.items()},'全组耗时（s）',src,'line',2.67,xlabel='TP4 的正式测量轮次')
    plot(d,'pay13',['1 次','3 次','5 次','10 次','20 次'],{label:[med(trace['TP4',code])*n+(trace['TP4','prep']if code=='cached'else 0)for n in [1,3,5,10,20]]for code,label in paths.items()},'累计时间估算（s）',src+' · TP4 中位耗时乘启动次数，首次制作单独加回','line',2.57,xlabel='相同布局的加载次数')
def fabricset(code):
    groupfiles=sorted((RAW/'comm').glob(code+'_r*.jsonl'))
    idx={}
    for seq in zip(*(jsons(p)for p in groupfiles),strict=True):
        x=seq[0]
        assert all(y['size']==len(groupfiles)and y['ok']and y['mode']==x['mode']and y['n']==x['n']and y['bytes']==x['bytes']and len(y['gpu'])==9 for y in seq)
        idx[x['mode'],x['n'],x.get('parts',0)]=med(max(g)for g in zip(*fields(seq,'gpu')))
    return idx
def mlpdata(code):
    z=sorted((RAW/'mlp').glob(code+'_r*.jsonl'));db={}
    for seq in zip(*(jsons(p)for p in z),strict=True):
        x=seq[0]
        assert all(x['rows']==v['rows']and x['path']==v['path']and v['size']==len(seq)and len(v['event'])==9 for v in seq)
        db[x['rows'],x['path']]=med(max(y)for y in zip(*fields(seq,'event')))
    return db
def fabric13(d):
    add=d.add
    sets=[('c89','8、9','ICN2'),('c810','8、10','ICN1'),('c1011','10、11','ICN1'),('c215','2、15','SYS'),('c8910','8、9、10、11','四卡'),('c8109','8、10、9、11','四卡'),('c811','4 至 11','八卡')]
    src='comm/ · '+' '.join(x[0]for x in sets)+' · fabric.py · inventory/topology.json'
    codes=[x[0]for x in sets];sizes=[1,8,128,512,4096]
    f={t:fabricset(t)for t in codes}
    topo=jo(RAW/'inventory/topology.json')
    for t,nums,mode in sets[:4]:
        a,b=nums.split('、');assert topo['PPU'+a][int(b)]==mode,(a,b,mode,topo['PPU'+a][int(b)])
    def get(k,n,t='c8910',p=0):return f[t][k,n,p]
    add('fabric13','相同消息大小下不同通信组的 AllReduce 耗时','16 8 9 9 10 10 10','设备编号|组别|10 KiB|80 KiB|1.25 MiB|5 MiB|40 MiB',
         [[nm,label,*[fmt(get('allreduce',m,t))for m in sizes]]for t,nm,label in sets],src)
    a=[1,8,16,32,64,128,256,512,1024,2048,4096]
    plot(d,'link13',[str(x)for x in a],{nm:[get('allreduce',m,t)/get('allreduce',m,'c89')for m in a]for t,nm in [('c810','ICN1 / ICN2'),('c215','SYS / ICN2')]},'耗时比',src,'line',2.72,xlabel='参与一次归约的隐状态行数',base=1)
    add('collect13','同一组四卡在不同集合通信操作上的实测开销','13 12 12 14 12','完整向量|AllReduce|AllGather|ReduceScatter|Broadcast',
         [[nm,*[fmt(get(k,m))for k in ('allreduce','allgather','reducescatter','broadcast')]]for m,nm in zip(sizes,['10 KiB','80 KiB','1.25 MiB','5 MiB','40 MiB'])],src)
    add('topo13','双卡服务在两种设备组合下的实际输出吞吐','13 7 11 11 11 11 11','输入 / 输出|并发|组内原版|跨组原版|组内改后|跨组改后|跨组增幅',
        [[condition(x),x['key'][0],fmt(x['a']),fmt(y['a']),fmt(x['b']),fmt(y['b']),signedpct(y['gain'])]for x,y in zip(pair('t_b45','t_join45'),pair('sys215','syma215'))],'t_b45 t_join45 sys215 syma215 · regular · inventory/topology.json')
    add('contig13','四卡一次归约多段数据所节省的派发与新增的搬运','10 9 11 11 11 10 11','每段行数|段数|逐段归约|连续布局|先拼后拆|连续变化|拼拆变化',
        [[m,p,fmt(x),fmt(y),fmt(z),signedpct(y/x-1),signedpct(z/x-1)]for m in (1,8,128,512)for p in (4,8)for x,y,z in [[get(k,m,'c8910',p)for k in ('separate','contiguous','packcopy')]]],src)
    heat(d,'when13',['每段 '+str(n)+' 行'for n in (1,8,128,512)],[s+' × '+str(p)for s in ['连续','拼拆']for p in (2,4,8)],
         [[100*(1-get(k,n,'c8910',p)/get('separate',n,'c8910',p))for k in ('contiguous','packcopy') for p in (2,4,8)]for n in (1,8,128,512)],src,1,'%',True,height=2.32)
    ns=[1,8,64,128,512,1024,2048]
    add('async13','四卡归约和独立矩阵计算的串行与异步排布','9 11 11 10 10 11 11','输入行数|独立计算|单独归约|串行|异步|节省时间|相对节省',
        [[n,fmt(x),fmt(y),fmt(s),fmt(u),signed(s-u),signedpct(1-u/s)]for n in ns for x,y,s,u in [[get(k,n)for k in ['gemm','collective','serial','async']]]],src)
    plot(d,'overlap13',[str(n)for n in ns],{nm:[(1-get('async',n,t)/get('serial',n,t))*100 for n in ns]for nm,t in [('双卡 ICN2','c89'),('双卡 SYS','c215'),('四卡','c8910'),('八卡','c811')]},'相对节省（%）',src,'line',2.79,xlabel='独立矩阵计算和归约的输入行数',base=0)
    src='mlp/rev2 · mlp/rev4 · realmlp.py'
    names=['serial','overlap','reduce_once','two_packs','full']
    mlp={t:mlpdata(t)for t in ('rev2','rev4')}
    mset=[1,8,16,128,512,1024]
    add('ffn13','主模型第一层 FFN 在四组独立输入上的执行耗时','7 9 10 10 11 11 11','卡数|每组行数|逐次同步|逐次异步|只合归约|两批计算|一批计算',
          [[nt,n,*[fmt(mlp[t][n,k],1)for k in names]]for nt,t in [(2,'rev2'),(4,'rev4')] for n in (1,8,128,512,1024)],src)
    ns=[1,4,8,16,32,64,128,256,512,1024]
    plot(d,'ffn13rate',[str(n)for n in ns],{lab:[100*(1-mlp['rev4'][n,k]/mlp['rev4'][n,'serial'])for n in ns]for lab,k in [('异步归约','overlap'),('合并归约','reduce_once'),('两批计算','two_packs'),('一批计算','full')]},'相对节省（%）',src,'line',2.74,xlabel='四组输入中每组的行数',base=0)
    agreement=[]
    for t,label in [('rev2','双卡'),('rev4','四卡')]:
        complete=flat(jsons(p)for p in sorted((RAW/'mlp').glob(t+'_r*.jsonl')))
        for key,nm in zip(names,['逐次同步','逐次异步','只合归约','两批计算','一批计算']):
            sub=[r for r in complete if r['path']==key]
            agreement.append([label,nm,len(sub),sumf(sub,'same'),pct(max(fields(sub,'relative_to_serial')),4),pct(max(fields(sub,'rel')),4)])
    add('sameffn13','各张卡上分组计算的数值与两种参照的差异','9 12 9 10 13 13','组别|路径|记录数|逐位相同|相对逐次同步|相对完整权重',agreement,src)
