from data import *
from plots import *
from second11 import stylelabels
def blocks(d):
    add=d.add
    A='s_ds27';B='s_b3';C='s_k2'
    kinds=['巡检报告',*stylelabels]
    key=[('regular',1),*[('style',i)for i in range(4)]]
    for kind,j in key:
        pair(B,A,kind);pair(B,C,kind)
    add('dswork11','同一主模型两种预测方式在五类任务中的表现','14 10 10 10 10 10 10','请求内容|普通生成|原生两步|并行七位|每轮接收|首位命中|七位全中',
        [[txt,*[fmt(speed(t,j,kind))for t in (B,C,A)],fmt(v['per'],3),pct(v['reach'][0],1),pct(v['reach'][6],1)]for txt,(kind,j)in zip(kinds,key)for v in [accept(A,j,kind)]],
        's_b3 s_k2 s_ds27 · regular 512/128 · style')
    heat(d,'dsdepth11',kinds,[f'第 {j} 位'for j in range(1,8)],[[100*y for y in accept(A,j,kind)['reach'][:7]]for kind,j in key],'s_ds27 · regular · style',1,unit='%',height=2.21)
    add('dscap11','主模型接入原生预测头与并行预测器的资源和吞吐','17 10 10 11 10 10 11','运行方式|模型占用|缓存容量|就绪时间|单路吞吐|八路吞吐|八路增幅',
        [[name,fmt(rr['memory']),rr['size'],fmt(rr['ready']),fmt(speed(t)),fmt(speed(t,4)),signedpct(speed(t,4)/speed(B,4)-1)if t!=B else '—']for name,t in [('普通生成',B),('原生两步',C),('并行七位',A)]for rr in [runner(t)]],
        's_b3 s_k2 s_ds27 · regular · service.log')
    plot(d,'dsb11',['1','2','4','8','16'],{label:speeds(t,'group')for t,label in [(B,'普通生成'),(C,'原生两步'),('s_k3','原生三步'),(A,'并行七位')]},'输出吞吐（token/s）','s_b3 s_k2 s_k3 s_ds27 · group','line',2.76,xlabel='代码生成并发数')
    raw=rows('train','teacher');ex=rows('train','extract');s=rows('train','markov')[0]
    keys=['token','plain','markov']
    labels=['只用近期 token','独立位置预测','加入 Markov 头']
    add('trset11','小型并行预测器的数据划分与监督窗口','12 16 10 10 11 10','用途|请求序号|请求数|回答总长度|可用窗口|输出达上限',
        [[label,f'{a} 至 {b-1}',b-a,sum(len(x['ids'])for x in q),s['n'+k],sum(x['stop']=='length'for x in q)]for label,a,b,k in [('训练',0,768,'train'),('验证',768,896,'dev'),('测试',896,1024,'test')]for q in [[v for v in raw if a<=v['i']<b]]],
        'train/teacher · train/markov · train/extract')
    assert sum(x['n']for x in ex)==sum(s[k]for k in ['ntrain','ndev','ntest'])
    def stats(k):return next(x for x in rows('train',k)if 'test'in x)
    def ep(k):return [x for x in rows('train',k)if 'epoch'in x]
    plot(d,'learn11',list(map(str,range(1,15))),{label:fields(ep(k),'accept')for k,label in zip(keys,labels)},'平均连续命中数','train/token · train/plain · train/markov · 验证集','line',2.6,xlabel='训练轮次',limit=(1.0,2.93))
    add('blockhit11','三种预测结构在独立测试请求中的连续命中数','17 10 10 10 10 10 11','预测结构|选用轮次|第 1 位|到第 2 位|到第 3 位|到第 4 位|窗口均值',
        [[label,r['bestepoch'],*r['test']['reach'],fmt(r['test']['accept'],4)]for k,label in zip(keys,labels)for r in [stats(k)]],'train/token · train/plain · train/markov · test')
    m=stats('markov')['test']
    plot(d,'blockgap11',['第 1 位','第 2 位','第 3 位','第 4 位'],{'当前位置命中':[v/m['count']*100 for v in m['ind']],'连续命中到该位置':[v/m['count']*100 for v in m['reach']]},'测试窗口占比（%）','train/markov · test','bar',2.41,limit=(0,100),fmtvalue=1)
    tests=[r for r in rows('train','markov')if r.get('dataset')=='test']
    add('toggle11','同一预测器改变 Markov 项系数后的连续命中','11 12 12 12 12 12','系数|第 1 位|到第 2 位|到第 3 位|到第 4 位|窗口均值',
        [[fmt(r['weight'],1),*r['reach'],fmt(r['accept'],4)]for r in tests],'train/markov · test · weight')
    idx=['巡检归纳','日志脚本','工单续写','逐字复制','比率计算','英文诊断','告警函数','分组统计']
    def sub(t):
        r=rows('train',t+'_test')
        assert len(set(x['i']for x in r))==len(r)==128
        return [sum(sum(x['reach'])for x in p)/sumf(p,'n')for j in range(8)for p in [[a for a in r if a['category']==j]]]
    heat(d,'bytask11',labels,idx,[sub(k)for k in keys],'train/*_test · category 0 至 7',2,height=1.67)
    test=next(x for x in tests if x['weight']==1.)
    add('gate11','连续置信度筛选对测试窗口的影响','10 12 12 12 12 13','阈值|不提议窗口|提出候选|接收候选|候选接收率|每窗口接收',
        [[fmt(r['tau']),r['empty'],sum(r['issued']),sum(r['accepted']),pct(sum(r['accepted'])/sum(r['issued'])),fmt(sum(r['accepted'])/test['count'],3)]for r in test['curve']if r['tau']in [0.,.1,.2,.3,.5,.8,.95]],'train/markov · test · curve')
    taglist=['d_orig','d_sync','d_k1','d_plain','d_blk','d_gate']
    names=['原版异步调度','原版同步调度','独立草稿一步','独立位置预测','加入 Markov 头','再加置信度筛选']
    for t in taglist:pair('d_orig',t,'domain')
    add('blkspd11','新工单请求中的并行预测与服务吞吐','18 11 11 11 11 11 11','服务方式|单路提出|单路接收|单路吞吐|八路提出|八路接收|八路吞吐',
        [[name,*flat([[fmt(accept(t,i,'domain')['k'],3)if j>1 else'—',fmt(accept(t,i,'domain')['per'],3)if j>1 else'—',fmt(speed(t,i,'domain'))]for i in range(2)])]for j,(name,t)in enumerate(zip(names,taglist))],'d_orig d_sync d_k1 d_plain d_blk d_gate · domain')
    add('blktask11','更换提示与输出任务后的单路服务吞吐','14 11 11 11 11 11','请求内容|原版异步|独立草稿|独立位置|Markov 头|加筛选',
        [[txt,*[fmt(speed(t,j,kind))for t in taglist if t!='d_sync']]for txt,(kind,j)in zip(kinds,key)],'d_orig d_k1 d_plain d_blk d_gate · regular 512/128 · style')
    flow(d,'dslogic11',[
        ['目标模型','确认输出前缀','取有效特征行','记录末尾序列','保存推进位置'],
        ['并行起草','合并两类输入','同算四组得分','逐位修正得分','按顺序截取'],
        ['统一验证','还原主词表 ID','提交候选块','检查连续命中','写回有效结果']
    ],'src/block.py · src/latent.py')
    proof=jo(BASE/'typeset/11/links.json')
    assert 'dsTheory'in proof and 'dsPackage'in proof
