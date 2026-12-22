"""Create an audit workbook directly from results. Formulas have cached numeric results."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path('../实验/scripts').resolve()))
import evidence as ev
import xlsxwriter as xw
from data import *
preview='--preview' in sys.argv
tables=ev.collect(strict=not preview)
ev.check_micro()
path=Z/('test.xlsx' if preview else 'chapter.xlsx')
w=xw.Workbook(str(path),{'strings_to_urls':False,'strings_to_formulas':False})
w.set_properties(dict(title='第十六章 量化实验数据与判定依据',author='技术方案编制',comments='工作簿使用归档结果重新计算，数值单元格保留完整精度。'))
navy='#14334C';teal='#066D72';subtle='#456579';textc='#193D50';orange='#A14B1C'
def fmt(**opts):return w.add_format(dict(font_name='Microsoft YaHei',font_size=10,font_color=textc,valign='vcenter')|opts)
title=fmt(font_color='white',bg_color=navy,font_size=15,bold=True,indent=1)
hint=fmt(font_color=subtle,bg_color='#EAF2F4',font_size=10,indent=1,text_wrap=True)
toplink=fmt(font_color='#0A616A',bg_color='#DDEEEE',font_size=10,bold=True,align='center',underline=1)
heading=fmt(font_color='white',bg_color=teal,bold=True,align='center',text_wrap=True,bottom=1,bottom_color='#D8EAEE')
positive=fmt(font_color='#045E53',bg_color='#DAF0EA',bold=True)
negative=fmt(font_color=orange,bg_color='#FCEADB',bold=True)
stripe=fmt(font_color=teal,bg_color='#E6F3F3',bold=True,indent=1)
lnk=fmt(font_color='#0A616A',bg_color='#EAF4F3',bold=True,indent=1,underline=1)
italic=fmt(font_color=subtle,indent=1,text_wrap=True)
kind={'p':'0.00%;[Red]-0.00%;0.00%','l':'0.000%;-0.000%;0.000%','d':'#,##0.00','m':'#,##0.000','i':'#,##0','z':'0.000000','e':'0.000E+00','q':'0.0000%'}
styles={}
for ix in [0,1]:
    for typ in ['n','t','tag','b','center',*kind]:
        opts=dict(bg_color=['#FFFFFF','#F1F6F8'][ix],font_color=(teal if typ=='b' else textc))
        if typ in kind:opts.update(num_format=kind[typ],align='right',indent=1)
        else:opts.update(align='center'if typ in ('center','tag')else 'left',indent=0 if typ in ('center','tag')else 1,bold=typ=='b',text_wrap=typ=='t')
        styles[ix,typ]=fmt(**opts)
idx=w.add_worksheet('查阅说明')
links=[]
def sheet_defaults(sh):
    sh.hide_gridlines(2);sh.set_landscape();sh.set_paper(9);sh.fit_to_pages(1,0)
    sh.set_margins(.24,.24,.5,.48);sh.set_footer('&L第十六章  量化适配与推理优化&R&P / &N')
    sh.set_zoom(88);sh.set_tab_color(teal)
def sheet(name,label,description,cols,records,freeze=2,h=22,form=None):
    sh=w.add_worksheet(name);sheet_defaults(sh)
    links.append((name,label,len(records),description))
    n=len(cols)
    sh.merge_range(0,0,0,n-2,f'{len(links):02d}     {label}',title)
    sh.write_url(0,n-1,"internal:'查阅说明'!A1",toplink,'返回索引')
    sh.merge_range(1,0,1,n-1,description,hint);sh.set_row(0,34);sh.set_row(1,35);sh.set_row(2,30)
    for j,(k,lab,width,typ) in enumerate(cols):
        sh.set_column(j,j,width);sh.write(2,j,lab,heading)
    sh.freeze_panes(3,freeze)
    sh.autofilter(2,0,2+len(records),n-1);sh.repeat_rows(0,2)
    sh.print_area(0,0,2+len(records),n-1)
    for i,r in enumerate(records,3):
        sh.set_row(i,h)
        for j,(key,lab,width,typ) in enumerate(cols):
            val=r.get(key)
            if key=='card' or key=='ref_card':val=int(val) if val not in ('',None)else None
            f=styles[(i-3)%2,typ]
            expression=form(r,key,i+1) if form else None
            if expression and val is not None:sh.write_formula(i,j,expression,f,val)
            elif val is None:sh.write_blank(i,j,None,f)
            else:sh.write(i,j,val,f)
    return sh
def mark(s,col,n,start=4):
    for v,sty in [('同时满足',positive),('未同时满足',negative)]:
        s.conditional_format(f'{col}{start}:{col}{n+start-1}',dict(type='cell',criteria='==',value='"'+v+'"',format=sty))
def cols(spec):
    return [tuple([k,lab,float(width),typ])for k,lab,width,typ in (z.split('/') for z in spec.split())]
allq=tables['qualification'];scores=tables['score'];through=tables['throughput']
idq={(x['tag'],x['B'],x['input'],x['output']):i for i,x in enumerate(through,4)}
ids={(x['label'],x['dataset']):i for i,x in enumerate(scores,4)}
def takeaways():
    global overview
    cases=[('q410',1,128,128,'21、67'),('fit4',1,128,128,'21、70'),('fit2',1,128,128,'70'),('w4kv2',1,128,128,'61、70'),
        ('fit4',8,128,128,'29、61'),('mix10',1,128,128,'61、70'),('rep8',8,128,128,'34、70'),
        ('both9',1,128,128,'1、66'),('both9',4,128,128,'66、70'),('both9',8,128,128,'66、70'),
        ('xl2',1,32768,64,'64'),('xlt3',1,32768,64,'64'),('gxl9',1,32768,64,'64'),
        ('n11',1,32768,64,'65'),('n7',1,8192,64,'65'),('n7',1,16384,64,'65'),('n7',1,32768,64,'65'),('n10',1,32768,64,'65')]
    pick=[]
    for a,b,m,n,page in cases:
        for i,r in enumerate(allq,4):
            if (r['tag'],r['B'],r['input'],r['output'])==(a,b,m,n):
                pick.append(dict(r,row=i,page=page))
    def mirror(r,k,i):
        col=dict(baseline='H',tps='I',gain='J',ceval='K',gsm='L',judgement='M').get(k)
        if col:return "='联合判定'!"+col+str(r['row'])
    sm=sheet('重点结果','核心版本与失效条件','每行回链至联合判定。吞吐单位为 token/s。双任务计分时按原始题长作答，长输入吞吐是独立的固定工作量测试。独立对照缺少双任务评分。',cols('label/部署配置/27/b tag/实测/12/tag ref/对照/12/tag B/并发/8/i input/输入/11/i output/输出/9/i baseline/对照吞吐/12/d tps/实测吞吐/12/d gain/增幅/13/p ceval/中文损失/13/l gsm/数学损失/13/l judgement/本章判定/16/center page/章内页码/12/center'),pick,form=mirror)
    overview=sm
    mark(sm,'L',len(pick))
    sm.fit_to_pages(1,1)
    sm.set_tab_color(navy)
    sm.conditional_format('I4:I'+str(len(pick)+3),dict(type='data_bar',bar_color='#96D3C6',bar_negative_color='#F4BE97',bar_solid=True,bar_axis_position='middle'))
takeaways()
def qual(row,k,i):
    if k in ['tps','baseline']:
        tar=row['tag' if k=='tps'else 'ref']
        return "='延迟与吞吐'!F"+str(idq[tar,row['B'],row['input'],row['output']])
    if k in ['ceval','gsm'] and k in row and row[k]!=None:
        return "='任务评分'!O"+str(ids[row['label'],k])
    if k=='gain':return f'=I{i}/H{i}-1'
    if k=='judgement':
        return f'=IF(COUNT(K{i}:L{i})<2,"独立对照",IF(AND(J{i}>=0.2,MAX(K{i}:L{i})<0.01),"同时满足","未同时满足"))'
qualsh=sheet('联合判定','同一配置的精度与吞吐','以两项任务的正确率相对损失均低于 1%、同一物理卡的输出吞吐提高至少 20% 判定。独立对照未计入双任务联合判定。点击筛选，可查看特定输入长度和并发数。',cols('label/部署配置/27/b tag/实测编号/14/tag ref/对照编号/14/tag card/卡号/8/i B/并发/8/i input/输入词元/11/i output/输出词元/11/i baseline/对照吞吐/12/d tps/实测吞吐/12/d gain/吞吐增幅/13/p ceval/中文损失/13/l gsm/数学损失/13/l judgement/本章判定/16/center'),allq,form=qual)
mark(qualsh,'M',len(allq))
for row in scores:row['slack']=(row['before']-1)//100-row['broken']+row['corrected']
def scoreformula(r,k,i):
    if k=='slack':return f'=INT((H{i}-1)/100)-(J{i}-I{i})'
    return {'after':f'=H{i}+I{i}-J{i}','accuracy':f'=K{i}/G{i}','base_accuracy':f'=H{i}/G{i}','point_delta':f'=L{i}-M{i}','loss':f'=(H{i}-K{i})/H{i}'}.get(k)
sheet('任务评分','逐题配对与正确率变化','ceval 使用验证集 1,346 题，gsm 使用测试集 1,319 题。纠正为基线错误、量化正确，失分为反向变化。损失为负代表本次多答对。无效按错。余量表示距离严格低于 1% 还可净少答对的题数，负值为超出题数。',cols('label/配置/27/b dataset/任务/10/tag tag/实测/16/tag ref/基线/12/tag card/卡号/8/i ref_card/基线卡/9/i N/总题数/10/i before/基线正确/12/i corrected/纠正/8/i broken/失分/8/i after/实测正确/12/i accuracy/实测正确率/14/p base_accuracy/基线正确率/14/p point_delta/正确率差/13/l loss/相对损失/13/l invalid/无效答案/11/i truncated/到达上限/11/i slack/余量（题）/13/i'),scores,form=scoreformula)
flip=[]
for item in scores:
    ds=item['dataset'];t=item['tag'];b=item['ref']
    for x,y in zip(ev.rows(t+'/'+ds+'.jsonl'),ev.rows(b+'/'+ds+'.jsonl')):
        if x['hit']==y['hit']:continue
        flip.append(dict(label=item['label'],ds=ds,ref=b,run=t,subject=x.get('subject','数学'),idx=x.get('i',x.get('id')),gold=x['gold'],ori=y.get('pred') or '未提取',mod=x.get('pred') or '未提取',effect='纠正' if x['hit'] else '失分',key=x['prompt'][:16],n0=y['n']if ds=='gsm'else None,n1=x['n']if ds=='gsm'else None,stop0=y.get('stop'),stop1=x.get('stop')))
sheet('答题变化','从总分追到具体题号','仅列正误互换的题目。中文按学科及原始编号定位，数学按测试文件从 1 开始的行号定位。输出长度和停止原因取自数学记录，length 表示触及上限。输入摘要保留前 16 位。',cols('label/方案/26/b ds/任务/10/tag ref/基线/11/tag run/实测/16/tag subject/学科/35/n idx/题号/9/i gold/参考答案/15/tag ori/基线答案/15/tag mod/实测答案/15/tag effect/变化/10/center n0/基线输出词元/16/i n1/量化输出词元/16/i stop0/基线停止/14/tag stop1/量化停止/14/tag key/输入摘要/22/tag'),flip)
words={'orig':'高精度基线','four':'四位重估','dual':'联合专用读写'}
seqs=[dict(r,label=words[r['variant']])for r in tables['single']]
if seqs:
    def sval(r,k,i):
        return {'after':f'=D{i}+E{i}-F{i}','accuracy':f'=G{i}/C{i}','loss':f'=1-G{i}/D{i}','slack':f'=INT((D{i}-1)/100)+G{i}-D{i}'}.get(k)
    sheet('单请求复核','固定单请求重新测量质量','以输入顺序每 8 题分配给 8 个单卡实例，同一道题固定使用同一物理卡。每个实例同时只有一道题在处理。右侧为常规并发评分时同一配置的答对数。',cols('label/版本/20/b dataset/任务/11/tag N/总题数/11/i before/基线答对/12/i corrected/纠正/10/i broken/失分/10/i after/本版答对/12/i accuracy/正确率/14/p loss/相对损失/14/l slack/余量（题）/12/i invalid/未提取/10/i truncated/到达上限/11/i ref/并发编号/13/tag batch_correct/并发答对/13/i'),seqs,form=sval)
    sheet('题目分组','每个独立实例的计分记录','8 个编号按从零开始的文件行序号对 8 取余得到。汇总结果以各组总正确数除以总题数。各组样本量可能不同。',cols('run/运行编号/22/b card/物理卡/12/i dataset/任务/12/tag shard/分组/11/i items/题目数/12/i passed/答对数/14/i'),tables['shards'],freeze=1)
if tables['single_flip']:
    sf=[dict(r,label=words[r['variant']],key=r['prompt'][:16])for r in tables['single_flip']]
    sheet('单题差异','单请求下发生正误变化的题号','按输入顺序与同一物理卡的原精度版本配对。参考答案、原始提取与本次提取均按文本保存。未取得标准格式的答案显示为空。',cols('label/版本/20/b dataset/任务/10/tag shard/分组/10/i ord/行序/10/i subject/学科/34/n item/题号/10/i gold/参考答案/16/tag original/原始提取/15/tag retest/本次提取/15/tag change/变化/10/center key/输入摘要/21/tag'),sf)
metrics='tag/运行编号/14/b card/卡号/8/i B/并发/8/i input/输入词元/11/i output/输出词元/11/i '
def medianformula(r,k,i):
    col={'tps':'H','tps_min':'H','tps_max':'H','sec':'G'}.get(k)
    if not col:return None
    fn={'tps_min':'MIN','tps_max':'MAX'}.get(k,'MEDIAN')
    start=(i-4)*5+4
    return f"={fn}('逐轮计时'!{col}{start}:{col}{start+4})"
sheet('延迟与吞吐','正式轮次的吞吐与请求时延','吞吐以 token/s 为单位，整批时间以秒计，时延以 ms 计。吞吐和完成时间为 5 轮中位数。时延以全部请求为样本，P95 使用相邻顺序统计量线性插值。',cols(metrics+'tps/吞吐中位/13/d tps_min/最低吞吐/13/d tps_max/最高吞吐/13/d sec/整批秒/12/m ttft/首词中位/13/d tpot/后续间隔/12/d e2e/请求时延/14/d p95/请求P95/14/d'),through,freeze=1,form=medianformula)
sheet('逐轮计时','预热以外的全部计时轮次','每档 0 至 4 共 5 轮。吞吐按并发数乘每请求输出词元数再除以整批时间计算。请求时延为轮内请求中位数。预热轮与流式事件完整保存在 speed.jsonl。',cols(metrics+'repeat/轮次/8/i sec/整批秒/12/m tps/吞吐/13/d ttft/首词毫秒/14/d tpot/间隔毫秒/14/d e2e/时延毫秒/14/d'),tables['rounds'],freeze=1,form=lambda r,k,i:f'=C{i}*E{i}/G{i}' if k=='tps'else None)
sheet('工单检索','按表长和检索位置检查命中','人工合成工单，严格匹配六位字符串。位置按目标在整表的行号计算。最长一档为 1,536 行。调度上限 4,608 或 32,768，具体数值见运行索引。',cols('tag/实测编号/14/b card/卡号/10/i lines/表格行数/13/i pos/目标位置（%）/16/i count/题目数/11/i minlen/最短输入/13/i maxlen/最长输入/13/i hit/精确命中/14/i'),tables['retrieval'],freeze=1)
sheet('空间核算','管理页与实际容量换算','对三个配置重新启动进程，记录状态组、注意力组和分配池。每请求块数在所有组中相加，词元容量向下取整。该数值未将最大活动序列数提高到等效并发。',cols('tag/配置编号/13/b length/请求上限/14/i pool/共享块数/14/i blocks/每请求块数/16/i reported/报告词元量/18/i quota/逐组块数/44/center'),tables['cache'],freeze=1,form=lambda r,k,i:f'=INT(C{i}*B{i}/D{i})'if k=='reported' else None)
kl=[]
for i in layers:
    vals=dict(layer=i)
    for col,tr,kind,train in [('fit','rht','all',True),('all','rht','all',False),('off','rht','nonc',False),('lm','rht','lm',False),('lmnc','rht','lmnc',False),('a','raw','k8v4',False),('b','raw','k4v8',False)]:
        vals[col]=mean(select(K(tr,kind,train),layer=i),'orel')
    pol=load('kv_policy.json')
    vals.update(diff=vals['off']-vals['all'],protect='保留' if i in pol['correction']['4']['skip'] else '压缩',pair=pol['raw']['pair']['layers'][str(i)],dp=pol['raw']['400']['layers'][str(i)])
    kl.append(vals)
sheet('逐层误差','全注意力层的误差与保护选择','误差均相对未量化注意力输出。双端为四位码本键和整头四位值。左侧的保护名单按校准组排序，最后两列对应相同的逻辑字节总预算。',cols('layer/层号/8/i fit/校准组双端/15/l protect/保护名单/11/center off/双端未修正/14/l all/双端已修正/14/l diff/误差下降/13/l lm/仅键未修正/14/l lmnc/仅键已修正/14/l a/K8与V4/12/l b/K4与V8/12/l pair/层内选择/13/tag dp/全局选择/13/tag'),kl,freeze=1,form=lambda r,k,i:f'=D{i}-E{i}' if k=='diff' else None)
wa=[]
for x in wt:
    wa.append(dict(layer=x['i'],module=x['kind'],N=x['n'],K=x['k'],bits=x['b'],group=x['g']or'整矩阵',clip=x['clip'],alpha=x['alpha'],weight=x['wl2'],out=x['yl2'],cos=x['cos'],top=x['top'],mib=x['bytes']/2**20))
sheet('权重误差','实测权重与激活的九组编码对照','N 为输出行数，K 为输入宽度。误差为相对二范数。最大列一致表示量化前后最大输出分量所在列相同的行占比。容量含码字与尺度。',cols('layer/层号/8/i module/逻辑投影/25/n N/N/10/i K/K/10/i bits/位宽/8/i group/组长/12/center clip/范围比例/12/p alpha/缩放指数/11/d weight/权重误差/13/l out/输出误差/13/l cos/余弦/13/z top/最大列一致/14/p mib/载荷MiB/13/m'),wa)
sm=[]
for (i,name),ar in group(sq,['i','name']).items():
    a=min(ar,key=lambda t:t['fit8']+.25*t['fit16']);base=ar[0];use=a['fit8']<=.035
    sm.append(dict(layer=i,name=name,alpha=a['alpha'],fit=a['fit8'],orig=base['eval8'],chosen=a['eval8'],use='整数'if use else '浮点',final=a['eval8']if use else base['eval16'],single=a['eval16'] if use else base['eval16']))
sheet('激活校准','256 个物理投影的精度决策','用校准组最小化八位输入误差加浮点输入误差的四分之一，超过 3.5% 则回退。原始和选择列为多行路径，最终误差在独立输入上测量。',cols('layer/层号/8/i name/物理模块/30/n alpha/指数/10/d fit/校准误差/14/l orig/原始误差/14/l chosen/选择后误差/14/l use/多行输入/13/center final/保护后误差/15/l single/单行参考/14/l'),sm)
fit4=[dict(r,gain=r['before']-r['after'])for r in rows('refit4.jsonl')]
sheet('四位重估','四位编码的输入缩放与组内尺度更新','256 份物理模块。指数在校准输入上按 G64 选择，固定指数后比较 G32 的三种结果。每列误差使用相同的独立输入。末列为缩放后误差减去三轮重估后的误差。',cols('i/层号/8/i name/物理模块/30/n alpha/缩放指数/12/d raw/直接编码/15/l before/输入缩放/15/l after/三轮重估/15/l gain/误差下降/16/l'),fit4,form=lambda r,k,i:f'=E{i}-F{i}' if k=='gain'else None)
kvrows=[]
for (tr,mode),x in group([r for r in kv if r['id']>=4],['tr','mode']).items():
    kvrows.append(dict(tr=tr,mode=mode,n=len(x),**{k:mean(x,k) for k in ['krel','vrel','orel','cos','p95','nratio','top1','top8','kl']}))
sheet('缓存编码','键值组合的独立输入回放','raw 表示原坐标，had 表示普通旋转，rht、r2、r3 分别使用种子 1222、421、1618。每组 64 个层与序列组合。P95 为逐头误差分位数的组合均值。',cols('tr/坐标/10/tag mode/编码/12/tag n/组合数/10/i krel/键误差/12/l vrel/值误差/12/l orel/输出误差/13/l cos/输出余弦/14/z p95/头误差P95/14/l nratio/范数比/12/z top1/首位相同/13/l top8/前八重合/13/l kl/KL散度/12/z'),kvrows)
rw=[]
for kind,name in [('writecheck','写入'),('fastverify','读取')]:
    data=rows(kind+'.jsonl')
    for r in data:
        if 'stock' not in r:continue
        y=r['fused'if kind=='writecheck'else 'paired']
        rw.append(dict(fn=name,seq=r.get('j',r.get('id')),layer=r.get('i',r.get('layer')),P=r.get('p',3072),B=r.get('b',1),N=r.get('n',max(r.get('lens',[0]))),x=r['stock'],y=y,g=1-y/r['stock'],rel=r['rel']if 'rel'in r else max(r['errors'])))
sheet('缓存读写','同输入同页表的写入和解码对照','每行均为 7 轮中位数，单位 μs。写入后的输出由同一解码器检查，读取以原后端为参考。混合批次长度取最大值，输出差取组内最大值。',cols('fn/方向/10/b seq/序列/9/i layer/层号/9/i P/内核页长/13/i B/批量/9/i N/长度/11/i x/原实现/14/m y/专用实现/14/m g/用时缩短/14/p rel/输出相对差/18/q'),rw,freeze=1,form=lambda r,k,i:f'=1-H{i}/G{i}' if k=='g' else None)
dp=[]
for r in pg:
    if 'f32'not in r:continue
    dp.append(r)
sheet('分段分析','分页注意力的分段数与显式还原','计时针对第 47 层同一查询，在同一份 262 B 缓存上比较。单位为 μs。显式还原含注意力计算，单独解包不含注意力。',cols('p/页长/11/i n/有效长度/12/i full/单独解包/14/m sep/显式还原/14/m f8/8段/12/m f16/16段/12/m f32/32段/12/m f64/64段/12/m f128/128段/12/m sep_fused/分离与融合差/18/q'),dp)
wk=[]
for t in ['pr0','pr8','pr4','pr1','pr2']:
    rr=[r for r in tables['profiles'] if r['tag']==t]
    wk.append(dict(tag=t,count=sum(x['count'] for x in rr),ms=sum(x['ms']for x in rr),**{k:sum(x['ms']for x in rr if x['name']==k)for k in ['_mv','_once','_single']}))
sheet('设备事件','每步解码的设备内核时间','按 pr0、pr8、pr4、pr1、pr2 分别列出基线、八位、四位、平滑首版及修正版。独立性能分析运行连续记录四步，全部时间均为各内核事件累计时长除以四，单位 ms。',cols('tag/实测编号/14/b count/每步总事件/16/i ms/全部累计/18/m _mv/普通点积/18/m _single/带缩放点积/18/m _once/独立缩放/18/m'),wk,freeze=1)
ops=[]
for r in mc:
    ops.append(dict(n=r['n'],k=r['k'],m=r['m'],b=r['bits'],g=r['g'],mode=r['mode'],us=r['us'],rel=r['rel'],low=min(r['times']),high=max(r['times'])))
sheet('投影微测','输入行数改变时的投影内核代价','bf 为原生，sep 为还原后计算，auto 在单行使用向量点积，多行使用分块融合。时间单位 μs。误差相对同一码字解码后的 FP32 点积，未在原生行混入编码误差。',cols('m/输入行/10/i n/输出宽度/14/i k/输入宽度/14/i b/位宽/9/i g/组长/11/i mode/路径/12/tag us/中位数/14/m low/最小值/14/m high/最大值/14/m rel/实现相对差/16/q'),ops,freeze=1)
nt=[]
for r in rows('nibble.jsonl'):
    a=r['a']
    meta={'bn':a[0],'bk':a[1],'nw':a[2],'stages':a[3],'impl':['直接浮点','半精度位变换','有符号转换'][a[4]]}if type(a)==list else {'impl':{'bf':'高精度','single':'原 G32 内核'}[a]}
    nt.append(dict(m=r['m'],n=r['n'],k=r['k'],us=r['us'],rel=r['rel']if a!='bf'else None,**meta))
sheet('四位多行','多组同时读取的分块试验','每个形状使用 8 行输入，含两种参考与 33 种分块和解码组合。每组依次使用六份矩阵，5 次计时取中位数，单位 μs。输出差以原码字解码后执行的浮点计算为参考。',cols('m/行数/9/i n/输出宽度/13/i k/输入宽度/13/i impl/解码方式/18/b bn/分块N/11/i bk/分块K/11/i nw/线程束/10/i stages/流水级数/12/i us/中位数/14/m rel/输出相对差/17/q'),nt)
gsel=[dict(r,pick='采用'if r['selected']else'')for r in tables['groups']]
sheet('分组选择','55 个浮点输入模块的分组复核','按六种通道缩放指数选取每层每组数的最优候选。按 2、4、8 组依次筛选，首个校准误差通过的选择进入实现。16 组与 1 组为单独对照。',cols('i/层号/8/i name/物理投影/29/n ng/分组数/11/i g/每组列数/14/i alpha/指数/10/d fit8/八位校准/16/l eval8/八位检验/16/l fit16/浮点校准/16/l eval16/浮点检验/16/l pick/部署/12/center'),gsel)
gc=[]
for r in rows('groupcheck.jsonl'):
    gc.append(dict(**r,route='整数分组'if r['m']>=1024 else '浮点输入'))
sheet('分组切换','44 个入选模块在 7 种行数下的实现校验','独立序列采集的 128 行输入按需重复，逐项核对最后至多 128 行。实现差比较同一编码的参考实现。投影误差相对原始权重与激活。',cols('i/层号/8/i name/物理投影/31/n m/行数/12/i route/触发路径/14/tag ng/组数/10/i alpha/指数/10/d checked/检查行数/12/i delta/实现差/15/q loss/投影误差/15/l'),gc)
v=[dict(r,gain=1-r['native']/r['fused'],gib=r['n']*r['m']*4/(2**30),same='相同'if r['equal']else'不同')for r in rows('vendor.jsonl')]
sheet('大矩阵','设备整数库与原融合实现的同输入比较','时间单位 μs，均包含输入量化。比较先乘行尺度再乘列尺度的修正版。临时量仅指本次调用新增的 INT32 矩阵。',cols('m/行数/12/i n/输出宽度/13/i k/输入宽度/13/i fused/融合实现/16/m native/整数库/16/m gain/时间缩短/15/p gib/临时GiB/14/m same/输出比较/14/center'),v,freeze=1,form=lambda r,k,i:{'gain':f'=1-E{i}/D{i}','gib':f'=A{i}*B{i}*4/2^30'}.get(k))
from replay import compare as compare_replica
op,tm=compare_replica(ev.ROOT/'replica',True)
sheet('算子复测','重新采集与计算的独立核对','对主测和复测逐行核对。数值变化列不含计时。时差等于复测值除以主测值后与 1 的距离，按有效项汇总。第 63 页给出总分布。',cols('test/原始记录/24/b N/记录条数/15/i changed/数值变化条数/20/i timed/有效计时项/17/i median/相对时差中位数/23/q p95/相对时差P95/20/q'),op)
sheet('复测计时','逐项计时波动与复测偏差','表中时间单位为微秒。行号从 1 开始，按记录名在 results 和 replica 中找到对应的 jsonl 行。相对变化保留方向。',cols('test/记录名/21/b row/行号/12/i metric/计时字段/18/tag original_us/主测/17/m replay_us/复测/17/m change/相对变化/17/q absolute/时差绝对值/19/q'),tm,form=lambda r,k,i:f'=E{i}/D{i}-1'if k=='change'else f'=ABS(F{i})'if k=='absolute'else None)
if tables['kv_fixed']:
    sheet('四位缓存对照','固定重估权重后增加四位缓存的边际变化','两个同卡试验使用相反的运行顺序。两版均用四位重估权重，比较四位缓存与浮点缓存。末四列为该组中文评测结果。吞吐单位为 token/s，容量单位为词元。',cols('order/运行顺序/19/n card/卡号/9/i base/浮点缓存/20/tag tag/四位缓存/20/tag B/并发/9/i input/输入/10/i output/输出/10/i cap0/原容量/15/i cap1/新容量/15/i increase/容量变化/15/p tps0/原吞吐/13/m tps1/新吞吐/13/m gain/吞吐变化/15/l before/原答对/12/i after/新答对/12/i corrected/纠正/10/i broken/失分/10/i'),tables['kv_fixed'],freeze=4,form=lambda r,k,i:f'=I{i}/H{i}-1'if k=='increase'else f'=L{i}/K{i}-1'if k=='gain'else None)
sheet('运行索引','配置、启动与管理器分配记录','字段来自 args.txt、startup.json 和 conversion.json。单题组从零开始。缓存容量是引擎的启动估算。skip 和 route 的拒绝信息见同名目录。',cols('tag/运行编号/20/b card/卡号/9/i arch/结构/12/tag w/权重路径/12/tag kv/缓存格式/25/tag seed/种子/10/tag protect/保护/10/tag fast/专用内核/12/tag tile/大分块/10/tag group_act/分组激活/12/tag native/整数库/11/tag limit/长度上限/12/i budget/调度上限/13/i calibration/统计表/11/tag solo/单题组/10/tag count/转换个数/11/i GiB/缓存GiB/12/d block/块词元数/12/i tokens/报告词元数/15/i state/启动状态/13/center'),tables['inventory'],freeze=2)
def charttable():
    labels=[['直接八位','四位重估','联合读写'],['权重与缓存','整段预填充','设备整数库']]
    tags=[['q810','fit4','both9'],['xl2','xlt3','n7']]
    full={(r['tag'],r['B'],r['input'],r['output']):(r['gain'],i)for i,r in enumerate(allq,4)}
    data=[]
    for g in range(2):
        for name,m in zip([['单路','四路','八路'],['8,192','16,384','32,768']][g],[[1,4,8],[8192,16384,32768]][g]):
            rec={'name':name,'ref':.20,'kind':['并发','输入长度'][g]}
            for k,tag in enumerate(tags[g]):
                sig=(tag,m,128,128)if g==0 else(tag,1,m,64)
                if sig not in full:return
                gain,row=full[sig]
                rec['t'+str(k)]=tag
                rec['v'+str(k)]=gain
                rec['r'+str(k)]=row
            data.append(rec)
    def src(r,k,i):
        if k.startswith('v'):return "='联合判定'!J"+str(r['r'+k[-1]])
    name='图表数据'
    tab1=sheet(name,'两组核心对照的绘图数据','上半部输入、输出均为 128 词元，横轴改变并发数。下半部固定单路和 64 词元输出，横轴改变输入长度。每个百分比由联合判定页引用，目标线为 20%。',cols('kind/维度/13/b name/档位/12/center t0/编号一/12/tag v0/增幅一/13/p t1/编号二/12/tag v1/增幅二/13/p t2/编号三/12/tag v2/增幅三/13/p ref/目标线/13/p'),data,form=src)
    for g in range(2):
        chart=w.add_chart({'type':'line'})
        rr=3+g*3
        def ref(col):return [name,rr,col,rr+2,col]
        for i in range(3):
            color=[orange,'#3E7493',teal][i]
            chart.add_series(dict(name=labels[g][i],categories=ref(1),values=ref(3+i*2),line={'color':color,'width':2.4},
                                marker={'type':['diamond','square','circle'][i],'size':6,'fill':{'color':color},'border':{'color':color}}))
        chart.add_series(dict(name='目标 20%',categories=ref(1),values=ref(8),line={'color':'#929DA4','width':1.6,'dash_type':'dash'}))
        chart.set_size(dict(width=540 if g==0 else 607,height=304))
        chart.set_title({'name':['同一输入输出长度下的并发收益','单路长输入时的吞吐增幅'][g],'name_font':{'name':'Microsoft YaHei','size':13,'color':navy}})
        chart.set_chartarea({'border':{'color':'#D8E7E8'},'fill':{'color':'#FFFFFF'}})
        face={'name':'Microsoft YaHei','size':10,'color':subtle}
        chart.set_legend({'position':'bottom','font':face})
        chart.set_x_axis({'label_position':'low','position_axis':'between','num_font':face,'line':{'color':'#D8E7E8'}})
        chart.set_y_axis({'num_format':'0%','min':-.6 if g==0 else 0,'max':.6 if g==0 else .5,'major_unit':.2 if g==0 else .1,
                          'num_font':face,'major_gridlines':{'visible':True,'line':{'color':'#E4EDEF'}}})
        overview.insert_chart('A23' if g==0 else 'G23',chart,{'x_offset':5,'y_offset':4})
    overview.merge_range('A40:M40','左图按相同并发数下的高精度基线计算。右图保留各实现的同卡对照，按运行索引核对预填充预算。图表数据页列出运行编号与未舍入的计算结果。',hint)
    overview.set_row(39,34)
    overview.print_area('A1:M40')
charttable()
sheet_defaults(idx);idx.set_tab_color(navy)
for i,v in enumerate([7,24,10,21,21,21,21,21]):idx.set_column(i,i,v)
idx.merge_range('A1:H1','第十六章     量化适配与推理优化     /     实验数据与复核',title);idx.set_row(0,42)
idx.merge_range('A2:H2','先看重点结果，再在联合判定页按配置与输入长度筛选。按运行编号可查两边的计时和评分。正文引用的底层记录可在实验包的 results 目录中定位。',hint);idx.set_row(1,34)
idx.merge_range('A4:H4','口径与范围',stripe);idx.set_row(3,25)
for i,txt in enumerate(['01    比较同一物理卡上的整批输出吞吐中位数。每个负载独立预热一次、正式计时五次。','02    相对损失以基线答对数为分母。联合判定使用未舍入数，负值代表该次量化版本答对更多题。','03    计算图、校准与分页微测独立于在线服务测量。题集结果描述本轮表现，不能替代采购方指定环境的正式验收。'],4):
    idx.merge_range(i,0,i,7,txt,italic);idx.set_row(i,24)
idx.merge_range('A9:H9','数据目录     /     点击表名跳转',stripe);idx.set_row(8,26)
for i,(name,label,count,desc)in enumerate(links,9):
    sty=styles[(i+1)%2,'n'];idx.set_row(i,25)
    idx.write(i,0,i-8,styles[(i+1)%2,'i'])
    idx.write_url(i,1,f"internal:'{name}'!A1",lnk,name)
    idx.write(i,2,count,styles[(i+1)%2,'i'])
    idx.merge_range(i,3,i,7,label,sty)
idx.set_row(9+len(links),25)
idx.merge_range(9+len(links),0,9+len(links),7,'目录第三列为数据行数。空白项表示该项没有对应测量或不适用。相对差与正确率以百分比显示。',hint)
idx.freeze_panes(2,0);idx.fit_to_pages(1,1);idx.activate()
w.close()
print(path,[(t,n)for t,l,n,d in links])
