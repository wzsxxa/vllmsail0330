from first20 import *
domain={'libreoffice_writer':'Writer','libreoffice_calc':'Calc','libreoffice_impress':'Impress'}
def fjs(name):return jo(RAW/'desktop'/(name+'.json'))
def steps(a):return flat(fields(a,'steps'))
def bad(a):return sumf(steps(a),'malformed')
def errors(a):return sumf(flat(fields(steps(a),'ops')),'err')
def completed(a):return [x for x in a if x['score']==1]
def longruns(a):return sum(t['finish']=='length'for t in steps(a))
def explain(a):
    values=collections.Counter(x['status']for x in a)
    return [values[k]for k in ['saved','repeated','unsupported','budget']]
def pilot20(d):
    add=d.add;tt=[fjs(k)for k in ['selection','transfer']]
    assert tt[0]['revision']==tt[1]['revision']and tt[0]['total']==tt[1]['total']==368
    assert len(set(fields(flat(fields(tt,'cases')),'id')))==91
    src='desktop/selection.json · transfer.json · untouched.score · unopened.score · selection.py · imore.py'
    active=group(flat(fields(tt,'cases')),lambda r:r['domain'])
    excluded=group(flat(fields(tt,'skipped')),lambda r:r['domain'])
    noedit=group(rows('desktop','untouched.score')+rows('desktop','unopened.score'),lambda r:r['domain'])
    checks=[]
    for dom,nm in domain.items():
        v=active[dom];r=excluded[dom];ct=collections.Counter(fields(r,'reason'))
        assert {x['id']:x['sha256']for x in v}=={x['id']:x['sha256']for x in noedit[dom]}
        assert sumf(noedit[dom],'score')==0
        checks.append([nm,len(v)+len(r),ct['extra_environment_steps'],ct['other_output'],ct['infeasible'],len(v),0])
    add('scope20','所选 OSWorld 版本中三个应用的任务筛选和原文件检查','12 10 11 11 11 9 12','应用|清单数|其他准备|另存结果|不可完成|纳入|原文件通过',checks,src)
    add('audit20','三类桌面文件的工具执行方式与完成依据','11 24 21 22','应用|模型能够使用的信息|可执行操作举例|结果检查范围',[
        ['Writer','任务、截图、文档状态及历史结果','选取段落、调整格式、添加页码','题目指定的内容与格式属性'],
        ['Calc','任务、截图、当前工作表及可见数据','选择区域、填充、写入公式和排序','工作表内容与指定区域属性'],
        ['Impress','任务、截图、页数和当前页对象','复制页面、修改对象和文字外观','页面、对象及指定展示属性']
    ],'app/agent.py · actions.py · visual.py · slides_agent.py · judge.py · ijudge.py')
    flow(d,'desktopflow20',[
        ['桌面初始化','复制原始文件\n打开并核对窗口','等待初始画面稳定\n读取任务说明','记录准备耗时'],
        ['任务执行','读取画面和状态\n提交当前问题','检查并执行动作\n失败时返回原因','记录至最终写回'],
        ['独立判定','核对原件和产物摘要\n调用题目原有函数','保留分项分数\n匹配同一任务','记录判定耗时']
    ],src+' · audit.py')
    p=['world0_full1','world0_full6','world0_small1','world0_small6']
    sr='visits/world0_* · app/design.py · agent.py · judge.py'
    assert len(fjs('plan0'))==224
    for t in p:assert len(cohort(p[0],t))==56
    a=[visits(t)for t in p]
    add('pilot20','改变图像宽度及每轮动作上限后的四组完整尝试','9 9 10 10 10 11 11 11','宽度|动作上限|推理轮|解析失败|执行报错|总输出|通过数|用时',
        [[v[0]['width'],v[0]['cap'],sumf(v,'rounds'),bad(v),errors(v),sumf(v,'otoks'),sumf(v,'score'),fmt(sumf(v,'total_s'))]for v in a],sr)
    add('invalid20','首次放宽动作数后无法执行的回复及实际占用','9 10 11 11 12 11 12','宽度|动作上限|涉及任务|无效占比|达生成上限|无效输出|模型耗时',
        [[v[0]['width'],v[0]['cap'],sum(any(z['malformed']for z in x['steps'])for x in v),pct(len(b)/sumf(v,'rounds')),sum(x['finish']=='length'for x in b),sumf(b,'oh'),fmt(sumf(b,'model_s'))]for v in a for b in [[z for z in steps(v)if z['malformed']]]],sr)
    fig,ax=plt.subplots(figsize=(7.56,2.66));frame(ax,'累计输出 token 数')
    names=['1440 · 1 项','1440 · 6 项','960 · 1 项','960 · 6 项']
    pos=np.arange(4)
    good=[sum(y['oh']for y in steps(v)if not y['malformed'])for v in a]
    fail=[sum(y['oh']for y in steps(v)if y['malformed'])for v in a]
    ax.bar(pos,good,color=N,width=.57,label='能够解析');ax.bar(pos,fail,color=O,bottom=good,width=.57,label='未能解析')
    ax.set_xticks(pos,names);legend(ax,[0,1])
    writefig(d,'discard20',fig,'stack',dict(keys=names,valid=good,invalid=fail),sr)
    names2=[('保持说明','structA_full'),('保持说明','structA_medium'),('简短说明 A','pairA_opt'),('简短说明 B','pairB_opt'),('补可见状态','viewA_large'),('补可见状态','viewA_medium')]
    src='visits/structA_* · pairA_* · pairB_* · viewA_* · structured.py · fast.py · visual.py'
    for nm,t in names2:assert len(cohort(p[0],t))==56
    add('improve20','分步调整动作输出和可见状态时的全题结果','14 8 9 10 10 10 9 11','执行方式|图宽|推理轮|解析失败|执行报错|主动保存|通过数|用时',[
       [nm,v[0]['width'],sumf(v,'rounds'),bad(v),errors(v),explain(v)[0],sumf(v,'score'),fmt(sumf(v,'total_s'))]for nm,t in names2 for v in [visits(t)]],src)
    trials=['pairA','pairB']
    add('risk20','采用 768 像素画面时同题配对的得失','8 10 10 11 11 11 12 12','次序|原通过|新通过|共同通过|仅原通过|仅新通过|原配对耗时|新配对耗时',[
        [q[-1],sumf(a,'score'),sumf(b,'score'),k['n'],sumf(a,'score')-k['n'],sumf(b,'score')-k['n'],fmt(k['a']),fmt(k['b'])]for q in trials for z in [cohort(q+'_ref',q+'_opt')]for a,b in [zip(*z)]for k in [measures(keep(z))]],src)
    trials2=['world0_full1','world0_full6','structA_full','pairA_opt','viewA_medium']
    heat(d,'stages20',['原图逐项','原图直接合并','原图约束','768 简化','960 补状态'],['主动保存','重复中止','不支持','预算耗尽'],[explain(visits(t))for t in trials2],sr+' · '+src,0,'',height=2.22)
