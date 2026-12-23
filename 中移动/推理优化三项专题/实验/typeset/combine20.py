"""Cross-application, device-crossover and guarded-route panels. Pairing never depends on elapsed time."""
from trial20 import *
def supplement20(d):
    src='visits/proof{M,N} · transfer{A,B} · confirm.py · transfer.py · visionM · visionA'
    trials=[('预测一','proofM'),('预测二','proofN'),('演示一','transferA'),('演示二','transferB')]
    z=[(lab,getpairs(t))for lab,t in trials]
    assert [len(v)for n,v in z]==[56,56,35,35]
    d.add('transfer20','启用预测头和更换应用时逐次执行与合并执行的判定','12 8 9 9 10 10 10 10','试验|题数|原通过|新通过|共同通过|仅原通过|仅新通过|均未通过',
          [[nm,*partition(v)]for nm,v in z],src)
    d.add('moved20','预测服务及演示文稿任务扩大计时范围前后的共同交付速度','12 8 10 10 11 10 10 11','试验|共同数|原执行|新执行|执行增幅|原全程|新全程|全程增幅',
          [[nm,len(keep(v)),*gaprow(v,1)[:3],*gaprow(v,3)[:3]]for nm,v in z],src)
    d.add('slides20','演示文稿上共同成功文件的两轮实际输入和文件操作','11 12 10 10 10 10 12 11','次序|方式|文件数|调用数|动作数|报错数|总输入|总输出',
          [[nm,mode,len(a),sumf(a,'rounds'),sumf(a,'nops'),errors(a),sumf(a,'htoks'),sumf(a,'otoks')]for nm,v in z[2:]for mode,a in zip(['逐次','合并'],zip(*keep(v)))],src)
    plot(d,'timebox20',[nm for nm,_ in z],{label:[(countfull(x,t)/countfull(y,t)-1)*100 for nm,v in z for x,y in [zip(*keep(v))]]for label,t in [('只计执行',1),('含准备和评分',3)]},
         '完成速度增幅（%）',src,'bar',2.45,base=100,ref='100% 参照',fmtvalue=1)
    flow(d,'order91',[
        ['逐次执行','一条指令\n原始画面','原版视觉服务\n单卡完成','写回及检查'],
        ['调整交互','最多六个动作\n缩图并补充状态','原版视觉服务\n同一张卡','写回及检查'],
        ['联合优化','相同操作接口\n相同画面和状态','投影合并加两步预测\n同型号另一张卡','写回及检查']
    ],'app/crossdesign.py · both_apps.py · env/cross.sh')
names91=['逐次','调整交互','联合优化']
arms91=['_raw','_ui','_joint']
def suite(tag0):
    names=[tag0+'A',tag0+'B']
    groups=[fjs(k)for k in names]
    assert groups[0] and len(groups[0])==len(groups[1])==273
    assert [(q[0].split('_')[1],q[1])for q in groups[0]]==[(q[0].split('_')[1],q[1])for q in groups[1][::-1]]
    p=[]
    standard=None
    for name in names:
        a,b,c=(visits(name+s)for s in arms91)
        assert tag('a'+name)['cards']==[12+(name[-1]=='B')]
        assert tag('b'+name)['cards']==[13-(name[-1]=='B')]
        assert len(a)==len(b)==len(c)==91
        assert not set(fields(a,'port'))&set(fields(c,'port')) and fields(a,'port')==fields(b,'port')
        assert [tag('a'+name)['checkpoint']]==[tag('b'+name)['checkpoint']]
        assert all(i['align']==128 for i in [jo(RAW/('b'+name)/'pair_0.json')])
        actual=sorted(a+b+c,key=lambda x:x['start'])
        expected=fjs(name)
        assert [(r['run'],r['id'],r['port'],r['cap'],r['width'])for r in actual]==[tuple(l[:5])for l in expected]
        for row in a,b,c:
            inputs=[(u['id'],u['inhash'])for u in row]
            if standard is None:standard=inputs
            assert standard==inputs
            assert max(fields(steps(row),'oh'))<=384
            for q in row:
                assert q['file_score']in (0.,1.) and q['score']==(0 if q['status']=='unsupported'else q['file_score'])
                assert q['rounds']<=12 and q['nops']+bad([q])<=12
        p.append(list(zip(a,b,c,strict=True)))
    return p
def duo(v,b=2,a=0):return [(z[a],z[b])for z in v]
def fullok(v):return [z for z in v if all(a['score']==1 for a in z)]
def eachapp(v):
    return [(nm,[x for x in v if x[0]['domain']==k])for k,nm in domain.items()]
def totalarm(v):
    row=[]
    for z,lab in zip(zip(*v),names91,strict=True):
        row.append([lab,int(sumf(z,'file_score')),sumf(z,'score'),sumf(z,'rounds'),sumf(z,'nops'),sum(w['status']=='unsupported'for w in z),fmt(sumf(z,'total_s'))])
    return row
def tritime(v,t=1):
    a,b,c=zip(*fullok(v))
    p,q,r=[countfull(u,t)for u in (a,b,c)]
    return [len(a),fmt(p),fmt(q),fmt(r),pct(p/q-1),pct(q/r-1),pct(p/r-1)]
def cross20(d):
    add=d.add
    src='visits/cross{A,B}_{raw,ui,joint} · crossdesign.py · equal.py · both_apps.py · fullscore.py'
    pairs=suite('cross');v=flat(pairs)
    assert len(v)==182
    add('all91','三套执行方式互换卡号和次序后全部文件的评分与操作','7 13 10 10 10 10 10 11','轮次|执行方式|文件通过|最终通过|模型调用|工具动作|不支持|总用时',[
        [k,*row]for k,z in zip('AB',pairs) for row in totalarm(z)],src)
    comparisons=[(k,duo(f))for k,f in zip('AB',pairs)]+[('合计',duo(v))]+[(k,duo(z))for k,z in eachapp(v)]
    add('delta91','联合优化与逐次执行在三个应用上的同题得失','11 9 10 10 10 11 11 11','范围|尝试对|原通过|新通过|共同通过|仅原通过|仅新通过|均未通过',
        [[k,*partition(z)]for k,z in comparisons],src)
    add('speed91','逐次执行与联合优化按同一批成功文件对照的耗时','11 9 10 10 11 10 10 11','范围|共同数|原执行|新执行|执行增幅|原全程|新全程|全程增幅',
        [[k,len(keep(z)),*gaprow(z,1)[:3],*gaprow(z,3)[:3]]for k,z in comparisons],src)
    traceplot(d,'pair91',duo(v),src)
    common=[('轮次 A',pairs[0]),('轮次 B',pairs[1]),('合计',v)]+eachapp(v)
    add('joint91','保持三种方式实际交付的文件完全一致后分解节省的时间','11 8 11 10 10 11 11 11','范围|文件数|逐次|调整交互|联合优化|交互增幅|再加服务|合计增幅',[
        [k,*tritime(z)]for k,z in common],src)
    x=fullok(v)
    add('per91','三组共同成功文件的请求数量和实际阶段时间','14 8 10 11 11 11 11 11','设置|请求数|总动作|总输入|总输出|模型|图片|动作耗时',
        [[nm,sumf(q,'rounds'),sumf(q,'nops'),sumf(q,'htoks'),sumf(q,'otoks'),*map(fmt,strip(q)[:3])]for nm,q in zip(names91,zip(*x))],src)
    plot(d,'byapp91',[k for k,_ in eachapp(v)],{nm:[sum(u[i]['total_s']for u in fullok(z))for k,z in eachapp(v)]for i,nm in enumerate(names91)},'共同成功文件累计用时（s）',src,'bar',2.37,fmtvalue=2)
    print('cross',times(duo(v)),times(constant([duo(q)for q in pairs])),tabci(duo(v)),tabci(duo(v),3),[gaprow(duo(v),i)for i in [1,3]])
