"""Small live summary for reviewers. All quoted metrics link to the paired data below."""
from sheets import *
def num(x):return x[1]if formula(x)else x[0]if isinstance(x,tuple)else x
def draw(book,w,data,heading,fields,tag,fmt='',side=0):
    chart=book.book.add_chart({'type':'bar' if len(data)>4 else'column'})
    labs=[q[0]for q in data];long=len(data)>8
    for i,(j,title) in enumerate(fields):
        c=[NUP,TEAL,'#BE683C'][i]
        chart.add_series({'name':title,
             'categories':[w.name,4,0,3+len(data),0],'values':[w.name,4,j,3+len(data),j],
             'categories_data':labs,'values_data':[num(row[j])for row in data],
             'fill':{'color':c},'border':{'none':True},'gap':65,
             'data_labels':{'value':True,'num_format':fmt,'font':{'size':8.3,'color':INK},'position':'outside_end'}})
    chart.set_chartarea({'border':{'color':'#CFDDE4'},'fill':{'color':'#FFFFFF'}})
    chart.set_title({'name':heading,'name_font':{'name':'Noto Sans CJK SC','size':11,'bold':True,'color':NAVY}})
    category={'num_font':{'name':'Noto Sans CJK SC','color':INK,'size':8.5},'line':{'color':'#D0DDE4'},'major_tick_mark':'none'}
    peak=max(float(num(q[j]))for q in data for j,lab in fields)
    values={'num_font':{'color':'#647A8D','size':8},'num_format':'0%'if '%'in fmt else'0',
            'min':0,'max':max(1.2*peak,.12),'major_gridlines':{'visible':True,'line':{'color':'#E7EFF4'}},
            'line':{'none':True},'major_tick_mark':'none'}
    if len(data)>4:
        category['reverse']=True;chart.set_x_axis(values);chart.set_y_axis(category)
    else:chart.set_x_axis(category);chart.set_y_axis(values)
    chart.set_legend({'position':'bottom','font':{'name':'Noto Sans CJK SC','size':9,'color':INK}})
    chart.set_size({'width':550,'height':466 if long else 340 if len(data)>4 else 272})
    start=5+len(data)
    w.insert_chart(start,0,chart,{'x_offset':3+side*569,'y_offset':5,'object_position':3})
    rows=25 if long else 19 if len(data)>4 else 15
    for k in range(start,start+rows):w.set_row(k,14.5)
    w.print_area(0,0,start+rows-1,9);w.fit_to_pages(1,1)
NUP='#294F73'
def timing_view(book,groups,refs):
    single=book.ch==11;tables=[]
    def ids(key,method):
        return [(i,q)for i,q in enumerate(groups,5)if q[0]==method and(q[1],*q[3:6])==key]
    def ref(i,c,x,style='p2'):return expr(f"'分组对照'!{c}{i}",num(x),style)
    def lower(q):
        loc=','.join(f"'分组对照'!I{a}"for a,b in q)
        return expr(f'MIN({loc})',min(num(v[8])for _,v in q),'p2')
    for row in groups:
        if row[0]!='首次对照'or row[2]!='A':continue
        n=row[1];b,s,o=row[3:6]
        if not single and(s,o)not in [(128,128),(2048,64)]:continue
        cond=n,b,s,o
        old,redo=[ids(cond,how)for how in ('首次对照','按块复测')]
        assert len(old)==len(redo)==3
        label=(f'{b} 路 {s}/{o}'if single else f'{n} 卡 {b} 路'+(' 长'if s>128 else' 短'))
        i,q=old[0];j,t=redo[0]
        loc=','.join(f"'分组对照'!K{a}"for a,br in redo)
        tables.append([label,ref(i,'G',q[6],'f2'),ref(i,'H',q[7],'f2'),ref(i,'I',q[8]),ref(j,'G',t[6],'f2'),ref(j,'H',t[7],'f2'),ref(j,'I',t[8]),lower(old),lower(redo),expr('SUM('+loc+')',sum(num(v[10])for _,v in redo),'int')])
    context='负载给出并发与输入 / 输出 token 数。'if single else'短为 128 / 128，长为 2048 / 64。'
    w=book.data('指标核对','同一组设备上启用投影合并和两步预测前后的吞吐',context+'前六个数值为 A 组的首次对照和按块复测，吞吐以 token/s 计。最低增幅取三组最小值。末列统计三组按块复测 15 批中达标数。',
         '负载|原吞吐|新吞吐|首次增幅|复测原值|复测新值|复测增幅|首次最低|复测最低|复测达标',tables,
         '23 14 14 15 15 15 15 15 15 15','分组对照、逐批计时 · 对应正文分组中位数和逐批核对',None,1,refs,[(3,.2),(6,.2),(7,.2),(8,.2)],NAVY)
    draw(book,w,tables,'A 组输出吞吐（token/s）',[(1,'原版'),(2,'两步预测与投影合并')],'short','0.0')
    draw(book,w,tables,'三组中的最低吞吐增幅',[(7,'首次对照'),(8,'按块复测')],'min','0.0%',1)
def task_view(book,groups):
    def direct(col,i,val,style='int'):return expr(f"'交付速度'!{col}{i}",num(val),style)
    x=[]
    for nm,key in [('两应用三轮','三轮合计'),('三应用交叉','交叉两轮'),('整页校验','校验两轮'),('按对象校验','按对象两轮'),('更换模型','换模型两轮')]:
        [(i,v)]=[(j,row)for j,row in enumerate(groups,5)if row[0]==key]
        r=5+len(x)
        x.append([nm,*[direct(c,i,q)for c,q in zip('CDEF',v[2:6])],expr(f'C{r}/B{r}',num(v[3])/v[2],'p2'),expr(f'D{r}/B{r}',num(v[4])/v[2],'p2'),expr(f'G{r}-F{r}',(num(v[4])-num(v[3]))/v[2],'p2'),direct('L',i,v[11],'p2'),direct('O',i,v[14],'p2')])
    w=book.data('指标核对','共同完成任务的速度与全部任务的通过率',
        'OSWorld 本地单文件试验。通过率计入全部尝试，速度按同一轮、同一原始文件且两边都成功的记录计算。全程含打开文件与评分。各轮按独立次数计数。',
        '任务范围|尝试对数|原通过|新通过|共同数|原通过率|新通过率|通过率差|执行增幅|全程增幅',
        x,'21 14 14 14 14 16 16 16 16 16','交付速度、同题配对 · 全部尝试与同题交付分别判定',None,1,'paired20 speed91 robust91 scopeall20 transfermodel20',[(8,1),(9,1)],NAVY)
    draw(book,w,x,'同一批成功任务的完成速度增幅',[(8,'执行部分'),(9,'含准备和评分')],'time','0.0%')
    draw(book,w,x,'成功次数占全部尝试的比例',[(5,'逐次执行'),(6,'调整后')],'rate','0.0%',1)
