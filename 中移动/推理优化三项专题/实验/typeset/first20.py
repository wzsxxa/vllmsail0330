from data import *
from plots import *
def visits(t):return rows('visits',t)
def cohort(a,b):
    p=visits(a);q=visits(b)
    assert [(r['id'],r['inhash'])for r in p]==[(r['id'],r['inhash'])for r in q]
    return list(zip(p,q,strict=True))
def accept20(x,y):return x['score']==y['score']==1
def measures(v):
    a,b=zip(*v,strict=True)
    s,t=sumf(a,'total_s'),sumf(b,'total_s')
    return dict(n=len(a),a=s,b=t,g=t/s,speed=s/t-1)
def keep(z):return [(u,v) for u,v in z if accept20(u,v)]
def hit(x):return int(x['delta'].get('prefix_cache_hits_total',0))
def pref(t,l,case):return [q for q in rows(t,'prefix')if q['s']==l and q['test']==case]
def matched(roots,name):
    data=[rows(t,name)for t in roots]
    for z in data:
        assert [(q['s'],q['q'])for q in z]==[(q['s'],q['q'])for q in data[0]]
    return data
def bypa(t,name,j):return [q for q in rows(t,name)if q['index']==j]
def opening20(d):
    add=d.add
    stand='proofA_ref';changed='proofA_opt'
    pairings=cohort(stand,changed)
    x,y=next((a,b)for a,b in pairings if a['id'].startswith('01b269ae'))
    assert accept20(x,y)
    src='visits/proofA_ref · proofA_opt · 01b269ae · compare_table'
    z=x['steps']+y['steps']
    add('example20','同一项表格填充任务两次成功执行的逐轮记录','14 12 9 9 11 11 10','配置|本轮动作|输入量|输出量|模型请求|执行工具|整轮时间',
        [[('逐次执行'if i<3 else'合并执行'),step,v['ih'],v['oh'],*[fmt(v[j],3)for j in ('model_s','execute_s','round_s')]]for i,(v,step)in enumerate(zip(z,['选择范围','填充空白','保存文档','三项连续'],strict=True))],src)
    fig,ax=plt.subplots(figsize=(7.38,1.84));frame(ax,'自开始操作经过的时间（s）','x')
    vals={}
    for i,(r,lab)in enumerate([(x,'逐次执行'),(y,'合并执行')]):
        pos=0;trace=[]
        for j,step in enumerate(r['steps']):
            b=1-i;width=step['round_s']
            ax.barh(b,width,.51,left=pos,color=COL[j if i==0 else 1],edgecolor='white',lw=1)
            ax.text(pos+width*.5,b,(['选择','填充','保存'][j]if i==0 else'连续执行三项'),ha='center',va='center',color='white',size=10)
            pos+=width;trace.append(width)
        vals[lab]=trace
        ax.text(r['total_s']+.05,1-i,fmt(r['total_s'],3)+' s',va='center',size=10,color=N)
    ax.set_xlim(0,4.15);ax.set_ylim(-.55,1.55);ax.set_yticks([1,0],list(vals));writefig(d,'examline20',fig,'trace',vals,src)
    src='noc14 long14 kc14 · context · measure.py'
    tags=['noc14','long14','kc14']
    for t in tags:pair(tags[0],t,'context')
    add('waiting20','不复用已有输入时增加上下文长度对等待时间的影响','11 10 11 11 11 11 11','输入长度|输出长度|原 TTFT|四位 TTFT|原 TPOT|四位 TPOT|原总时长',
        [[r['key'][1],r['key'][2],fmt(r['a_tt']/1000,3),fmt(r['b_tt']/1000,3),fmt(r['a_tp']),fmt(r['b_tp']),fmt(r['a_ms']/1000,3)]for r in pair('long14','kc14','context')],src)
    for t in tags:
        assert delta(selected(t,'context'),'prefix_cache_hits_total')==0
    plot(d,'waitctx20',[str(g[0]['s'])for g in grouped('long14','context')],{'第一次响应':[tt('long14',i,'context')/1000 for i in range(6)],'完整输出':[mf(batch('long14',i,'context'),'sec')for i in range(6)]},'客户端用时（s）',src,'line',2.67,xlabel='每条请求的输入 token 数')
    src='visits/proofA_ref · proofA_opt · raw/desktop/selection.json'
    add('choice20','同一组 56 项任务按是否成功分开核对终止状态','13 7 11 10 10 9 10 12','设置|任务数|主动保存|通过评分|重复中止|不支持|预算耗尽|总用时',
         [[lab,len(a),sum(v['status']=='saved' for v in a),sumf(a,'score'),*[sum(v['status']==k for v in a)for k in ('repeated','unsupported','budget')],fmt(sumf(a,'total_s'))]for lab,t in [('逐次执行',stand),('合并执行',changed)]for a in [visits(t)]],src)
    add('conditions20','各项服务试验的执行条件和每次比较固定的内容','14 27 32','场景|服务设置|配对依据',[
         ['长输入','单卡 BF16 权重，输出 64 个 token','输入 ID、输出长度和请求位置'],
         ['前缀复用','输入上限 65536 或 131072','文档版本、变化位置和会话顺序'],
         ['块分配','同卡固定 2 GiB，最多 8 条序列','相同请求、租户标记和释放次序检查'],
         ['连续调度','每实例 4 条序列，步预算 2048','到达间隔、输出长度和优先级'],
         ['多轮工具','8 条序列以内，独立会话状态','相同的工单、事件顺序和有效版本'],
         ['桌面操作','单卡视觉服务，桌面 1440 × 900','原始文件、任务编号、动作预算和评分函数']
    ],'runner.json · long14 kc14 lb14 lk14 pool6 poolk6 fifo6 prio6 dia7 visionA · desktop/selection.json')
    flow(d,'loop20',[
        ['请求接入','核对会话及版本\n读取可用的前缀','分配剩余显存块\n安排 Prefill','开始生成'],
        ['服务处理','按可用位置组批\n处理不同优先级','取出工具动作\n验证参数和边界','返回执行结果'],
        ['任务结束','应用已确认的返回\n检查任务终止条件','保存最终文件\n独立评分','核对成功与耗时']
    ],'sessions.py · tracesched.py · dialogs.py · app/agent.py · app/judge.py')
