"""Create the one-page comparison index and attach ten unaltered chapter pages."""
from pathlib import Path
import os,pymupdf as pdf,json,re
from fontpack import get_font
Z=Path(os.environ['Z'])
full=pdf.open(Z/'chapter.review.pdf')
sample=pdf.open(Z/'chapter.sample.pdf')
index=json.loads((Z/'chapter.json').read_text())
rows=[
  ('213、229','性能目标','只缩短解码时间，能否提速 20%？','在原方案的最长输入档，即使省去首词后的全部时间，吞吐最多提高 10.96%。',1),
  ('213–214','技术路线','权重量化和缓存量化分别在哪一步执行？','区分加载时的权重转换、逐词元缓存写入和按请求解码，分别记录精度选择。',14),
  ('214–219','权重校准','截断阈值设为峰值的 90%，哪些投影受损？','16 个查询投影只有 1 个受益，64 个上投影中却有 63 个受益。',21),
  ('220–221','反量化融合','权重压缩一半，为什么推理反而变慢？','门控与上投影先还原再计算耗时 427.70 μs，单行融合点积降至 87.26 μs。',26),
  ('222–223','旋转与编码','四位码本直接用于原始键，误差有多大？','在同一批回放数据上，随机旋转把注意力输出误差从 14.83% 降到 3.78%。',38),
  ('224–225','量化写入','写入合并后，怎样确认字节差异可控？','复核 400 组写入，检查无效槽和未使用空间，并比较末位置的注意力输出。',50),
  ('225','注意力读取','怎样利用一个字节里的两个四位码字？','历史长 4,096 时，固定 64 段，单请求读取内核由 78.53 μs 降到 52.00 μs。',55),
  ('226–227','敏感层保护','为什么保留四层高精度会触发两次启动失败？','修复后中文多答对 3 题，报告容量却从 566,784 降至 67,968 个词元。',60),
  ('228–229','长输入优化','先写出整数点积，为什么端到端更快？','32,768 词元输入、64 词元输出，吞吐提高 35.79%，另一张卡复测为 35.70%。',65),
  ('227–229','联合判定','精度和吞吐能否在同一配置下同时满足？','直接四位单路提速 47.55%，中文损失 1.175%。重估后分别为 44.06% 和 0.542%。',70)]
ps=[r[-1]for r in rows]
assert ps==[int(p.get_label())for p in sample]
d=pdf.open()
page=d.new_page(width=full[0].rect.width,height=full[0].rect.height)
d.insert_pdf(sample,links=False,annots=False)
page=d[0]
navy=(.075,.2,.3);teal=(.025,.425,.445);grey=(.253,.36,.423);rule=(.78,.842,.86)
light=(.953,.972,.974);white=(1.,1.,1.)
T='原方案与量化新章对照'
intro=['原方案第十六章位于第 213—229 页。下表按原章的技术问题，对照新章的实验与取舍。','点击表中任一行可进入相应选页，点击选页右上角可返回本页。页码沿用 72 页完整版。']
bottom=['验证口径','本章以基线答对数为分母计算相对损失，中文与数学两项均须低于 1%。吞吐在同卡、同工况下比较，','增幅须达到 20%。算子微测、缓存容量和服务吞吐分别报告。完整工况与逐题结果见配套工作簿。']
labels=['中移九天    /    总体技术方案','量化适配与推理优化    ·    评审选读','第十六章','原方案页码','具体问题与新增证据','新章页码','技术规范书  §3.1.3、§4.4.3','导读    /    选取 10 页']
chars=T+''.join(intro+labels+bottom)+''.join(''.join(x[:4])for x in rows)+''.join(str(x)for x in range(10))
ft={}
for key,face,wt in [('r','Noto Sans CJK SC','Regular'),('b','Noto Sans CJK SC','Bold'),('s','Noto Serif CJK SC','Regular')]:
    raw=get_font(face,wt,chars,True)
    ft[key]=pdf.Font(fontbuffer=raw)
    page.insert_font(fontname='Guide'+key,fontbuffer=raw)
def line(x,y,x2,y2,color=rule,width=.58):
    page.draw_line((x,y),(x2,y2),color=color,width=width)
def box(x,y,x2,y2,c):
    page.draw_rect((x,y,x2,y2),color=None,fill=c)
def txt(x,y,s,face='r',pt=10,color=navy,maxw=500,align='l'):
    f=ft[face];w=f.text_length(s,fontsize=pt)
    if w>maxw:
        pt=pt*maxw/w
        if pt<8.65:raise ValueError((s,pt))
        w=f.text_length(s,fontsize=pt)
    a=x if align=='l'else x-w if align=='r'else x-w/2
    page.insert_text((a,y),s,fontname='Guide'+face,fontsize=pt,color=color)
L=46.5;R=548.5
txt(L,38,labels[0],'r',9.5,navy);txt(R,38,labels[1],'b',9.5,teal,260,'r')
line(L,49,R,49)
txt(L,78,labels[2],'b',10.4,teal)
txt(L,109,T,'b',23.3,navy)
for j,s in enumerate(intro):txt(L,133+j*17,s,'s',10.35,grey,500)
y0=167;cap=26;h=50.0
box(L,y0,R,y0+cap,navy)
txt(L+9,y0+17,labels[3],'b',9.6,white)
txt(130,y0+17,labels[4],'b',9.6,white)
txt(R-11,y0+17,labels[5],'b',9.6,white,55,'r')
for j,(orig,topic,question,result,n)in enumerate(rows,1):
    y=y0+cap+(j-1)*h
    if j%2==0:box(L,y,R,y+h,light)
    txt(L+9,y+19,orig,'b',10.7,navy,67)
    txt(L+9,y+36,topic,'r',9.2,grey,69)
    txt(130,y+19,question,'b',10.85,navy,356)
    txt(130,y+36,result,'r',9.5,grey,359)
    txt(516,y+30,str(n).zfill(2),'b',13.5,teal,28,'c')
    line(532,y+21,536,y+25,teal,1.1);line(536,y+25,532,y+29,teal,1.1)
    line(L,y+h,R,y+h)
    page.insert_link(dict(kind=pdf.LINK_GOTO,**{'from':pdf.Rect(L,y,R,y+h)},page=j,to=pdf.Point(0,0)))
    d[j].insert_link(dict(kind=pdf.LINK_GOTO,**{'from':pdf.Rect(390,56,539,89)},page=0,to=pdf.Point(0,0)))
txt(L,720,bottom[0],'b',10.6,teal)
for j,v in enumerate(bottom[1:]):txt(L,740+j*16,v,'r',9.6,grey,500)
line(L,791,R,791)
txt(L,810,labels[6],'r',9,grey)
txt(R,810,labels[7],'b',9,teal,200,'r')
d.set_toc([[1,T,1]]+[[1,str(n)+'   '+index[str(n)]['title'],i+2]for i,n in enumerate(ps)])
d.set_page_labels([{'startpage':0,'prefix':'导读','firstpagenum':1}]+[{'startpage':i+1,'style':'D','firstpagenum':n}for i,n in enumerate(ps)])
d.set_metadata(dict(title='量化适配与推理优化方案  /  评审导读与选页',author='技术方案编制'))
dst=Z/'chapter.reader.pdf'
d.save(dst,garbage=4,deflate=True)
with pdf.open(dst)as r:
    assert len(r)==11 and len(r.get_toc())==11
    assert sorted(a['page']for a in r[0].get_links())==list(range(1,11))
    assert all([a['page']for a in r[i].get_links()]==[0]for i in range(1,11))
    assert all(r[i].get_text()==sample[i-1].get_text()for i in range(1,11))
    assert '�'not in r[0].get_text() and all(q[2]in r[0].get_text()for q in rows)
print('Reading guide',len(rows)+1)
