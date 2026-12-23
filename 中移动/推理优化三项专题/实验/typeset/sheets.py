"""Build the page-linked audit workbooks with explicit cached arithmetic for spreadsheet viewers."""
from data import *
import xlsxwriter as xw,unicodedata
from xlsxwriter.utility import xl_col_to_name as col
from datetime import datetime
from functools import lru_cache
NAVY='#173C5D';DEEP='#102E48';TEAL='#00796F';SKY='#EDF5F9';ICE='#E0F2F2';BROWN='#88401F';MUTED='#45647A';INK='#17364B'
def cells(t):return sum(2 if unicodedata.east_asian_width(i)in('F','W')else 1 for i in str(t))
def number(v):
    if isinstance(v,bool):return ('是' if v else'否'),'text'
    if v is None:return '—','text'
    if not isinstance(v,str):
        if type(v)==tuple: return v,v[-1]
        if isinstance(v,(int,np.integer)):return int(v),'int'
        if int(v)==v:return int(v),'int'
        return float(v),'dec'
    n=v.strip().replace('−','-')
    if len(n)<16 and re.fullmatch(r'[+-]?(?:0|[1-9]\d*)(?:\.\d+)?%?',n):
        digs=len(n.rstrip('%').partition('.')[2])
        if n.endswith('%'):return float(n[:-1])/100,'p'+str(digs)
        if digs:return float(n),'f'+str(digs)
        return int(n),'int'
    return v,'text'
def expr(f,x,fmt='dec'):return ('='+f,x,fmt)
def dec(x,n=2):return (x,'f'+str(n))
def percent(x,n=2):return (x,'p'+str(n))
def txt(x):return (str(x),'text')
def cell(v):
    if type(v)==tuple and len(v)==2:return v
    return number(v)
def typestyle(key):
    if key.startswith(('p','f')):
        h='0'+('.'+'0'*int(key[1:]) if int(key[1:])else'')
        if key.startswith('p'):h+='%'
        return h+';[Red]-'+h+';'+h
    return {'int':'0','dec':'0.00####','mini':'0.00E+00'}.get(key)
def formula(v):return isinstance(v,tuple) and len(v)==3 and v[0].startswith('=')
def target(sheet,row=1):return "internal:'"+sheet.replace("'","''")+"'!A"+str(row)
class Book:
    def __init__(self,ch,revision='release',name='evidence.xlsx'):
        self.ch=int(ch);p=BASE/'typeset'/str(ch);self.path=p/revision
        self.specification=jo(p/'ledger.json')
        self.i=jo(self.path/'inspect.json')
        assert not self.i['missing'],self.i['missing']
        self.objects=self.i['items']
        self.title=self.i['toc'][0][1]
        self.pages={i['key']:i['p']for i in self.objects if 'p'in i}
        self.labels={i['key']:i['label']for i in self.objects if i.get('label')}
        self.book=xw.Workbook(str(self.path/name),dict(strings_to_formulas=False,strings_to_urls=False,strings_to_numbers=False))
        self.book.set_properties(dict(title=self.title+'实验复核表',author='研发项目组',comments='复核表与报告使用同一批原始测量。',created=datetime(2026,12,22)))
        self.default=dict(font_name='微软雅黑',font_size=10,valign='vcenter',font_color=INK)
        self.h1=self.style(bg_color=DEEP,font_color='white',font_size=14,bold=True,indent=1)
        self.h2=self.style(bg_color=NAVY,font_color='white',font_size=11,bold=True,indent=1)
        self.band=self.style(bg_color=TEAL,font_color='white',font_size=11,bold=True,indent=1)
        self.hint=self.style(bg_color=SKY,font_color=MUTED,indent=1,text_wrap=True,font_size=10)
        self.faded=self.style(bg_color='#F1F6F8',font_color=MUTED,indent=1,text_wrap=True,font_size=9.5)
        self.hdr=self.style(bg_color='#315F79',font_color='white',align='center',bold=True,text_wrap=True,right=1,right_color='#7192A4')
        self.jump=self.style(bg_color=ICE,align='center',font_color=TEAL,bold=True,underline=1)
        self.warning=self.style(bg_color='#FDEBE2',font_color=BROWN,bold=True)
        self.good=self.style(bg_color='#E0F4EE',font_color=TEAL)
        self.w={};self.summ=[];self.index=[];self.counts={};self.widths={}
        self.home=self.tab('阅读索引',NAVY)
        self.loc=self.tab('图表定位',NAVY)
        self.nav=[]
        self.refs={}
    def style(self,**kw):return self.book.add_format({**self.default,**kw})
    @lru_cache(None)
    def rowfmt(self,k,z=0,lead=False,marked=False,small=False):
        x=dict(bottom=1,bottom_color='#DEE9EF',bg_color=('#F2F7FA'if z else'white'),text_wrap=True)
        if lead:x.update(bg_color='#DBEFEF'if z else'#E5F3F4',bold=True,font_color=NAVY)
        if marked:x.update(font_color=TEAL,bold=True)
        f=typestyle(k)
        if f:x.update(num_format=f,align='right',indent=1)
        else:x.update(align='left'if k=='left'else 'center',indent=1 if k=='left'else 0)
        if small:x['font_size']=9.3
        return self.style(**x)
    def tab(self,s,color=TEAL):
        assert s not in self.w
        w=self.book.add_worksheet(s);self.w[s]=w
        w.set_tab_color(color);w.hide_gridlines(2);w.set_zoom(85);w.set_paper(9);w.set_landscape();w.fit_to_pages(1,0)
        w.set_margins(.24,.24,.45,.45);w.set_footer('&L'+self.title+'&R第 &P 页  /  共 &N 页',{'margin':.18})
        return w
    def span(self,w,r,n,t,fmt=None,left=0,h=27):
        if left<n-1:w.merge_range(r,left,r,n-1,t,fmt or self.hint)
        else:w.write(r,left,t,fmt or self.hint)
        w.set_row(r,h)
    def width(self,w,ww):
        for j,n in enumerate(ww):w.set_column(j,j,n)
        self.widths[w.name]=ww
    def base(self,w,title,desc,ref,ww,left=2):
        self.width(w,ww);m=len(ww)
        self.span(w,0,min(m,10),title,self.h1,h=36)
        self.span(w,1,min(m,10),desc,self.hint,h=40 if cells(desc)>min(sum(ww[:10]),127)-8 else 28)
        if w!=self.home:w.write_url(2,0,target('阅读索引'),self.jump,'返回索引')
        else:w.write_url(2,0,target('图表定位'),self.jump,'查图表')
        self.span(w,2,min(m,10),ref,self.faded,1,32 if cells(ref)>sum(ww[1:10])-7 else 24)
        w.freeze_panes(4,left);w.repeat_rows(0,3)
    def line(self,w,r,arr,head=False,wrap=True):
        ww=self.widths[w.name];n=len(arr)
        needs=1
        for j,v in enumerate(arr):
            vt=v[1] if formula(v)else v[0]if type(v)==tuple else v
            if isinstance(vt,str):
                items=vt.splitlines()or ['']
                needs=max(needs,sum(max(1,math.ceil(cells(s)/max(6,ww[j]- (5 if head else 3))))for s in items))
            if head:w.write_string(r,j,str(v),self.hdr);continue
            x,key=cell(v)
            if key=='text' and (cells(x)>23 or ww[j]>=28):key='left'
            fmt=self.rowfmt(key,r%2,j==0,formula(v),len(arr)>11)
            if formula(v):w.write_formula(r,j,v[0],fmt,v[1])
            elif x is None:w.write_blank(r,j,None,fmt)
            elif isinstance(x,str):w.write_string(r,j,x,fmt)
            else:w.write_number(r,j,float(x),fmt)
        w.set_row(r,max(33 if head else 23,6+needs*15) if wrap else 22)
    def data(self,name,title,desc,header,body,ww,source,sec,left=2,refids='',accent=(),color=TEAL):
        body=list(body)
        assert body,name
        if type(header)==str:header=header.split('|')
        if type(ww)==str:ww=[float(v)for v in ww.split()]
        assert len(header)==len(ww) and all(len(y)==len(ww)for y in body),(name,len(ww),len(header),len(body[0]))
        w=self.tab(name,color)
        if refids:
            ids=refids.split()
            loc='、'.join(self.labels[k]for k in ids)
            src=loc+'    ·    '+source
            pages=' / '.join(str(x)for x in sorted(set(self.pages[k]for k in ids)))
        else:
            pages=str(self.pages.get(sec,''));src=source
        self.base(w,title,desc,src,ww,left);self.line(w,3,header,True)
        for i,v in enumerate(body):self.line(w,i+4,v)
        end=3+len(body)
        w.autofilter(3,0,end,len(ww)-1);w.print_area(0,0,end,len(ww)-1)
        for j,threshold in accent:
            w.conditional_format(4,j,end,j,dict(type='cell',criteria='<',value=threshold,format=self.warning))
            w.conditional_format(4,j,end,j,dict(type='cell',criteria='>=',value=threshold,format=self.good))
        self.nav.append([name,pages,len(body),title,source])
        self.counts[name]=len(body)
        return w
    def pointers(self):
        labels=['编号','页码','所属小节','图表标题','记录数','生成依据']
        self.base(self.loc,'图表定位    /    '+self.title,'点击编号可直达原表或图中各数据系列。页码与本次交付的 PDF 一致。每项的生成依据位于最后一列。','本页按正文出现顺序排列，可按小节与编号筛选。图中百分数按纵轴单位记录。',[16,9,17,54,10,51],1)
        self.line(self.loc,3,labels,True)
        for i,(q,nm,r,sz,sec,src)in enumerate(self.index,4):
            self.line(self.loc,i,[q['label'],q['p'],sec,q['text'],sz,src])
            self.loc.write_url(i,0,target(nm,r+1),self.jump,q['label'])
        self.loc.autofilter(3,0,3+len(self.index),5)
    def overview(self,summary,brief):
        w=self.home;ww=[20,16,12,51,52];self.width(w,ww);n=len(ww)
        self.span(w,0,n,self.title+'    /    实验复核表',self.h1,h=37)
        self.span(w,1,n,brief,self.hint,h=39)
        w.write_url(2,0,target('图表定位'),self.jump,'图表定位')
        self.span(w,2,n,'点击带下划线的名称可进入数据页。复核表中的绿色公式使用未舍入数值，浅橙色标出低于本项速度要求的记录。',self.faded,1,25)
        self.line(w,3,['复核入口','PDF 页码','记录数','核对内容','数据来自实验目录下的 raw 文件夹'],True)
        w.freeze_panes(4,1);w.repeat_rows(0,3)
        lines=self.nav[:]
        go=4
        for num,(j,desc)in enumerate([(0,'主要实验及判定依据'),(summary,'逐节查阅正文表格、插图数据与示意流程')]):
            self.span(w,go,n,desc,self.band,h=28);go+=1
            for i,v in enumerate(lines[j:summary if num==0 else len(lines)]):
                self.line(w,go,v)
                w.write_url(go,0,target(v[0]),self.jump,v[0]);go+=1
        self.span(w,go,n,'同一测量可出现在多个分析中，记录数按数据页分别计数。章节内的表格保留正文精度，逐批记录保留计算所需的原始精度。',self.hint,h=30)
        w.fit_to_pages(1,1)
    def finish(self,brief):
        n=len(self.nav)
        self.draw()
        self.pointers()
        self.overview(n,brief)
        self.book.close()
        (self.path/'bookcheck.json').write_text(json.dumps(dict(count=self.counts,links=len(self.index)),ensure_ascii=False,indent=1))
        print('workbook',self.title,len(self.w),'links',len(self.index),'rows',sum(self.counts.values()))
    def draw(self):
        sec=None;paragraph=None
        groups={}
        for q in self.objects:
            if q['kind']=='h2':
                sec=q;groups[q['label']]=(q,[])
            if q['kind']=='h3':paragraph=q
            if q['kind']in ('T','F'):groups[sec['label']][1].append((paragraph['label'],q))
        for ss,(sec,items)in groups.items():
            if not items:continue
            name=ss+' 图表';start=5
            w=self.tab(name,'#6182A0')
            nn=max([len(z['rows'][0])for _,z in items if z['kind']=='T']+[7])
            ww=[22,20]+[17]*(nn-2)
            self.base(w,ss+'    '+sec['text'],'各表与正文使用相同精度。插图下列出绘图数据。未单列单位的量沿用正文及图轴，标为“示意”的部分记录步骤顺序。','原始测试编号或脚本名标在对应标题下面。',ww,1)
            w.write_url(3,0,target('图表定位'),self.jump,'图表定位')
            self.span(w,3,nn,'点击每组数据下方的“回到图表定位”，可继续按正文编号查找。',self.faded,1,23)
            r=start
            for secid,q in items:
                kid=q['key'];ist=q['kind']=='T'
                data=self.specification['tables' if ist else 'charts'][kid]
                unit='';rows=data['rows']if ist else self.figrows(kid,data)
                assert rows and len(rows[0])<=nn and all(len(row)==len(rows[0])for row in rows),(kid,len(rows[0]),nn)
                if not ist:
                    g=data['record']
                    unit='    ·    示意'if data['kind']=='process'else '    ·    '+g['unit']if isinstance(g,dict)and g.get('unit')else ''
                src=data['source']
                self.index.append([q,name,r,len(rows)-1,secid,src])
                self.refs[kid]=(name,r)
                line=q['label']+'    '+q['text']+'    /    PDF 第 '+str(q['p'])+' 页'
                self.span(w,r,nn,line,self.h2 if ist else self.band,h=30)
                self.span(w,r+1,nn,src+unit,self.faded,h=35 if cells(src+unit)>sum(ww)-9 else 23)
                n=len(rows[0]);r+=2
                for i,vals in enumerate(rows):
                    if i==0:self.line(w,r,vals,True)
                    else:
                        x=[txt(v)if type(v)==str and re.fullmatch(r'0[0-9]{3,}',v)else v for v in vals]
                        self.line(w,r,x)
                    r+=1
                w.write_url(r,0,target('图表定位',len(self.index)+4),self.jump,'回到图表定位')
                if n<nn:self.span(w,r,nn,'',self.faded,1,22)
                r+=2
            pages=sorted(set(q['p']for _,q in items))
            self.nav.append([name,str(pages[0])+' – '+str(pages[-1]) if len(pages)>1 else str(pages[0]),len(items),ss+'  '+sec['text'],'本节图表共 '+str(len(items))+' 项，按正文出现次序列出'])
            w.print_area(0,0,r-1,nn-1)
        keyset={k for w in ('tables','charts')for k in self.specification[w]}
        assert keyset==set(self.refs),(keyset-set(self.refs),set(self.refs)-keyset)
    def figrows(self,key,f):
        r=f['record'];k=f['kind']
        if k=='process':return [['分组']+['步骤 '+str(i+1)for i in range(len(r[0])-1)],*r]
        if k=='matrix':
            return [['行条件','列条件','图中数值']]+[[x,y,r['v'][i][j]]for i,x in enumerate(r['labels'])for j,y in enumerate(r['cols'])]
        if isinstance(r,dict)and 'ticks'in r:
            return [['横轴取值',*[s[0]for s in r['series']]],*[[x,*[s[i+1]for s in r['series']]]for i,x in enumerate(r['ticks'])]]
        if k=='delivery':return [['配置','请求发出后的秒数','累计收到的 token']]+[[name,t,n]for name,tr in r.items()for t,n in zip(*tr,strict=True)]
        if k=='stairs':
            return [['配置','毫秒','累计输出']]+[[('原版'if a=='original'else'原生预测'),x,y]for a,b in r.items()for x,y in zip(*b,strict=True)]
        if k=='smallmultiples':
            return [['规模','分片序号','GiB']]+[[x,i,v]for x,*y in r for i,v in enumerate(y,1)]
        if k=='blocks':return [['序列','逻辑顺序','物理块号']]+[[i,j,x]for i,z in enumerate(r,1)for j,x in enumerate(z,1)]
        if k=='pairs':return [['应用','样本序号','逐次用时（s）','调整用时（s）']]+[[nm,i,*v]for nm,y in r.items()for i,v in enumerate(y,1)]
        if k=='schedule':return [['方式','请求序号','提交（s）','首响（s）','结束（s）']]+[[nm,*v]for nm,y in r.items()for v in y]
        if k=='scatter':return [['负载','组次','批次','增幅']]+[[nm,'ABC'[i//5],i%5+1,percent(v)]for nm,y in r.items()for i,v in enumerate(y)]
        if key=='discard20':return [['配置','能够解析','未能解析']]+[list(v)for v in zip(r['keys'],r['valid'],r['invalid'],strict=True)]
        if key=='cardgain13':
            return [['并发','输入','输出',*r.keys()]]+[[*z,*[percent(y[i])for y in r.values()]]for i,z in enumerate([(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)])]
        if k in ('traces','trace'):
            return [['序号',*r.keys()]]+[[i+1,*[s[i]if i<len(s)else '—'for s in r.values()]]for i in range(max(map(len,r.values())))]
        raise ValueError((key,k))
