"""An A4 reading copy with original chapter pagination and linked reviewer indexes.
Run with the independent PDFs in the given directory and their inspect.json files.
No full-model weights or reference office files are used for this step.
"""
import argparse,collections,os,json,math,sys,io
from pathlib import Path
from functools import lru_cache
import pymupdf as pdf
from fontTools.ttLib import TTFont
from fontTools import subset
import subprocess
H=Path(__file__).resolve().parent
R=pdf.Rect
# Reference pages below are from the 400-page overall proposal. New chapter pages are resolved by evidence key.
topics=(11,13,20)
names={11:'单卡图优化',13:'多卡并行',20:'长上下文与多模态 Agent'}
chapter={11:'第十一章',13:'第十三章',20:'第二十章'}
order={11:'01',13:'02',20:'04'}
pages={11:'149—172',13:'182—198',20:'255—271'}
cards={
11:[
 ('149–150','base11','生成一份报告时，用户主要在哪一步等待？',
  '输入从 128 增到 512 个 token，TTFT 从 81.33 增至 234.98 ms。'),
 ('150–155','guard11','分片索引能打开，是否就可以装载？',
  '从文件区间、张量大小和名称归属逐项核对，在分配设备显存前识别错误。'),
 ('155–161','boot11','权重读取只要 8 秒，为什么服务启动要等 96.92 秒？',
  '复用编译结果后，就绪时间降到 74.13 s，权重读取耗时基本不变。'),
 ('161–165','packservice11','两次投影合为一次，服务就一定更快吗？',
  '从矩阵行数、输出对齐和实际并发量比较融合前后的设备开销与整机吞吐。'),
 ('165–170','vocab11','独立草稿与主模型的词表相差 128 行，怎样处理？',
  '逐项验证了 151665 个 token 的 ID 对应关系，再处理未映射位置。'),
 ('165–170','mtp11','原生预测头一次多起草一个位置，哪些请求反而变慢？',
  '从三个候选增到四个，单路吞吐提高，八路由 336.57 降至 283.33 token/s。'),
 ('165–170','blockhit11','DSpark 并行预测怎样保留同一块内部的依赖？',
  '增加 Markov 头后，测试中每个窗口的平均连续命中量从 2.6308 增至 2.6927。'),
 ('171–172','recover11','推理接口正常返回，为什么数学题全部失分？',
  '四位 KV Cache 与两步预测直接联用时答对 0 题。逐行修正后首次恢复至 1260 题。'),
 ('171–172','hold11','更换输入并轮换服务启动次序后，提速能否复现？',
  '逐批检查 144 对结果，同时核对候选步数、首个 token 和后续更新间隔。')],
13:[
 ('182–184','scale13','为什么同一份模型从四卡扩至八卡反而变慢？',
  '同样提交八条短请求，原版吞吐由 528.32 降到 491.32 token/s。'),
 ('185–188','seg13','两个进程各取一半行数，错在哪里？',
  '三个投影共享一块存储，直接平分会错配区间。按投影分别切分后再拼接。'),
 ('185–188','check235','调整流水段边界，为什么最高装载量没有下降？',
  '去掉非所属段重复保留的词表矩阵，八段中的最高占用从 57.94 降至 55.62 GiB。'),
 ('189–190','reload13','预先保存双卡分片能省多少启动时间？',
  '首次改用专用分片后，一张卡的装载更快，服务就绪却由 90.89 s 变为 91.18 s。'),
 ('191–193','ffn13','把通信改为异步，为什么仍有等待？',
  '从逐次同步、异步和归约合并逐步比较，区分发起次数和计算粒度的影响。'),
 ('194–195','eptp235','换用专家并行，第一次响应提前后，整条请求能否更快？',
  '同卡组的六类负载中，启用 EP 后输出吞吐下降 11.87% 至 17.47%。'),
 ('195–196','pressure13','同一组六张卡能否同时保留 16 条长请求？',
  '原有容量只能放下 12 条满长请求。固定调度预算，在 12、13、16 路下逐批检查。'),
 ('196–197','recover13','一个副本退出后，哪些请求可以转交？',
  '核对 128 个请求编号、一次重发和最终收到的 12288 个 token。'),
 ('197–198','repeatwide13','固定卡数后，长输入短回答的增幅是否稳定？',
  '双卡按块读流时出现 19.36%。换用新工单，再比较两步和三步预测。')],
20:[
 ('255–256','example20','填充表格中的空白单元格，为什么需要三次推理？',
  '连续完成选择、填充和保存，同一份表格的执行时间从 3.468 降至 1.233 s。'),
 ('256–257','wire20','长输入下，为什么客户端看到的首个 token 明显晚到？',
  '输入 16384 个 token 时，仅改变流式读取方式，就少等了约 1.98 s。'),
 ('258–260','play20','四位 KV Cache 消除了抢占，回答是否也完全相同？',
  '反向提交后，逐条回放的 33 条输出均相同。并发回放时只有 15 条完全相同。'),
 ('258–260','route20','只给模型看最相关的三个段落，漏答了哪些题？',
  '中文检索的 200 题中有 4 题丢失。按分数对 20 题恢复全文后重新命中 200 题。'),
 ('261–264','shares20','紧急请求提前后，普通请求多等了多久？',
  '改变连续接纳急件的数量，同时看两类请求的等待中位数和 P95。'),
 ('265–268','events20','两次操作的返回顺序倒置后，哪一份状态可以继续用？',
  '分别检查工单、事件和版本，再核对相同画面和更新后画面的复用条件。'),
 ('268–270','pilot20','一次允许执行六个动作，为什么总用时反而增加？',
  '放宽动作数后，仍然出现无效输出和重复调用。动作格式、选区和执行结果分别检查。'),
 ('268–271','speed91','执行得快，是否仍然交付了相同的文件？',
  '三应用交叉试验中，共同完成的 56 对记录全程速度提高 131.28%，通过数从 65 降到 59。'),
 ('268–271','scopeall20','恢复未通过的文件后，还能快多少？',
  '交互和推理分别对照，计入准备与评分时间，保留全部失败尝试，再更换模型复测。')]}
def rgb(v):
    return tuple(int(v[i:i+2],16)/255 for i in (0,2,4))
navy,ink,muted,teal,fog,white,mist,amber,line=map(rgb,['10384B','1A3444','4B6373','00736C','F0F7F7','FFFFFF','B5DFDB','964B21','CBDADD'])
W=595.304
width=491
left=52
right=W-left
@lru_cache(None)
def location(k):
    style='Bold' if k=='H' else 'Regular'
    source=Path(os.environ.get('FONTDIR','.'))/f'NotoSansCJK-{style}.otf'
    family='Noto Sans CJK SC'
    if source.is_file():return source,0
    data=subprocess.check_output(['fc-match','--format','%{file}::%{index}',family+':style='+style],text=True).split('::')
    return Path(data[0]),int(data[1])
@lru_cache(None)
def full(k):
    p,i=location(k)
    if i:
        mem=io.BytesIO()
        TTFont(p,fontNumber=i,recalcTimestamp=False).save(mem)
        return pdf.Font(fontbuffer=mem.getvalue())
    return pdf.Font(fontfile=str(p))
def mini(k,alphabet):
    p,i=location(k)
    tt=TTFont(p,fontNumber=i,recalcTimestamp=False)
    assert not tt['OS/2'].fsType and tt['name'].getDebugName(1)=='Noto Sans CJK SC'
    lost=set(map(ord,alphabet))-set(tt.getBestCmap())
    if lost:raise ValueError('missing '+repr(sorted(lost)))
    opt=subset.Options()
    opt.layout_features=[]
    opt.desubroutinize=True
    opt.retain_gids=True
    opt.recalc_timestamp=False
    small=subset.Subsetter(opt)
    small.populate(text=alphabet)
    small.subset(tt)
    data=io.BytesIO()
    tt.save(data)
    return data.getvalue()
class Canvas:
    def __init__(self):
        self.actions=[]
        self.glyphs=collections.defaultdict(set)
        self.links=[]
    def panel(self,p,x,y,w,h,color):
        self.actions.append((p,None,(R(x,y,x+w,y+h),color)))
    def rule(self,p,y,x=left,span=width,c=line):
        self.panel(p,x,y,span,.55,c)
    def text(self,p,x,y,s,size=10,color=ink,bold=False,align='left',limit=0,lower=0):
        face='H'if bold else'B'
        f=full(face)
        n=size;w=f.text_length(s,fontsize=n)
        if limit and w>limit:
            n=n*limit/w
            if n<(lower or .87*size):raise ValueError((s,n,w))
            w=limit
        x-=w if align=='right'else w/2 if align=='center'else 0
        assert 12<x<W-12 and x+w<W-11 and 15<y<825,(p,x,y,w,s)
        self.glyphs[face].update(s)
        self.actions.append((p,face,(x,y,n,s,color)))
    def jump(self,p,x,y,w,h,goal):
        self.links.append((p,R(x,y,x+w,y+h),goal))
    def draw(self,out):
        parts={k:mini(k,''.join(sorted(chars)))for k,chars in self.glyphs.items()}
        for p,face,args in self.actions:
            sheet=out[p]
            if not face:
                rect,col=args
                sheet.draw_rect(rect,color=None,fill=col,width=0)
            else:
                x,y,size,s,col=args
                sheet.insert_font(fontname='Guide'+face,fontbuffer=parts[face])
                sheet.insert_text((x,y),s,color=col,fontsize=size,fontname='Guide'+face)
        for p,box,dst in self.links:
            assert 0<=dst<len(out)
            out[p].insert_link(dict(kind=pdf.LINK_GOTO,page=dst,to=pdf.Point(0,0))|{'from':box})
def section(pen,p,k,dest,meta,nameset):
    note={11:'同卡、同精度对照，首次测试按五批吞吐中位数计算增幅。答题时允许模型自行结束回答。',
          13:'同一组设备分别启停服务。切分、通信与调度分开计时，各项增幅没有相加。',
          20:'同轮、同任务、同原件配对。全程时间含文件准备、执行和独立判分，另列失败尝试。'}[k]
    pen.panel(p,0,0,W,40,navy)
    for x,w,c in [(52,85,0),(144,92,11),(242,92,13),(340,204,20)]:
        if c==k:pen.panel(p,x-6,37,w-6,3,rgb('43D2C2'))
        label=order[c]+'   '+names[c] if c else '返回总览'
        pen.text(p,x,25,label,9.6,white if k==c else mist,True)
        if c!=k:pen.jump(p,x-4,6,w-3,30,dest[c])
    pen.text(p,left,70,chapter[k]+'     /     技术规范书 3.1.'+order[k][-1]+' 与 4.4.'+order[k][-1],10,teal,True)
    pen.text(p,right,70,'原方案第 '+pages[k]+' 页',10,muted,False,'right')
    pen.text(p,left,104,meta['title'].split(' ',1)[1],19.2,navy,True,limit=width)
    pen.text(p,left,128,note,10,muted,limit=width)
    pen.panel(p,left,147,width,27,navy)
    for x,s in [(left+11,'原方案'),(left+85,'技术问题与实测结果'),(right-54,'本章页码')]:
        pen.text(p,x,165,s,9.3,white,True)
    for i,(prior,key,ask,finding) in enumerate(cards[k]):
        y=174+63.7*i
        j=nameset.get(key,key)
        view=meta['positions'][j]
        if not i%2:pen.panel(p,left,y,width,63.7,fog)
        pen.text(p,left+11,y+25,prior,10.1,muted,True)
        pen.text(p,left+85,y+24,ask,11.25,navy,True,limit=346)
        pen.text(p,left+85,y+43,finding,9.7,muted,limit=346,lower=8.45)
        pen.text(p,right-30,y+35,f'{view:02d}',15,teal,True,'center')
        pen.rule(p,y+63.3)
        pen.jump(p,left,y,width,63.5,p+view)
    pen.text(p,left,774,'点击各行可跳至相关实测页。正文右上角可返回本章导读或总览。',9.7,muted)
    pen.text(p,right,774,'阅读全文  →',10.4,teal,True,'right')
    pen.jump(p,right-86,751,86,32,p+1)
    pen.rule(p,792)
    pen.text(p,left,811,'真武 810E    /    评审导读',9,muted,True)
    pen.text(p,right,811,'本章正文 '+str(meta['pages'])+' 页     /     '+str(meta['tables'])+' 张表     /     '+str(meta['figures'])+' 幅图',9,muted,False,'right')
def header(pen,i,k,destination):
    pen.text(i,74.7,34,'真武 810E    /    '+chapter[k]+'    /    '+names[k],8.2,muted)
    pen.text(i,454,34,'本章导读',8.6,teal,True,'right')
    pen.text(i,524.5,34,'返回总览',8.6,teal,True,'right')
    pen.rule(i,43.5,x=74.8,span=454.1)
    pen.jump(i,401,19,62,23,destination)
    pen.jump(i,465,19,68,23,0)
def cover(pen,dest,info,scope):
    t=sum(z['tables']for z in info.values())
    f=sum(z['figures']for z in info.values())
    total=sum(z['pages']for z in info.values())
    pen.panel(0,0,0,W,184,navy)
    pen.panel(0,0,0,W,5,rgb('29BDAD'))
    pen.text(0,left,42,'中移九天     /     大模型推理计算图优化与多卡调度研发服务',10.5,mist,True)
    pen.text(0,right,42,'总体技术方案',10.5,white,True,'right')
    pen.text(0,left,94,'真武 810E 推理优化实测',26.5,white,True)
    pen.text(0,left,123,'单卡图优化     /     多卡并行     /     长上下文与多模态 Agent',12.1,white)
    pen.text(0,left,159,f'正文 {total} 页      /      {t} 张表格      /      {f} 幅图',10,mist)
    pen.text(0,right,159,'三章合订本    ·    评审导读',10,mist,False,'right')
    pen.text(0,left,218,'按技术规范书条款查阅',14.3,navy,True)
    pen.text(0,right,217,'点击各行进入对应章节的实测导读',9.5,muted,False,'right')
    pen.rule(0,232)
    lines={
       11:('18 / 18 组','中位增幅达到 20%',
           '原版 vLLM 读取权重用时 8.19 s，从进程启动到服务就绪却需要 96.92 s。',
           '在原版图执行基础上合并投影并启用两步预测，单路短报告吞吐从',
           '37.74 提高至 59.73 token/s。首次对照共 90 批，仍有 1 批低于目标。'),
       13:('54 / 54 组','中位增幅达到 20%',
           '双卡、四卡和八卡分别与原版同卡数对照。首次对照的 270 批中，',
           '267 批达到目标。更换客户端读取方式后，双卡有一组增幅仅为',
           '19.36%。我们保持卡数不变，在新工单上重新比较两步和三步预测。'),
       20:('91 项','办公文件任务',
           '在 OSWorld 的三类办公应用中，逐次执行与按对象确认分别运行两轮。',
           scope[0],scope[1])}
    for j,k in enumerate(topics):
        y=233+136*j
        heading=info[k]['title'].split(' ',1)[1]
        a,b,*notes=lines[k]
        pen.text(0,left,25+y,chapter[k]+'    /    规范书 3.1.'+order[k][-1]+'、4.4.'+order[k][-1],9.6,teal,True)
        pen.text(0,left,52+y,heading,14.6,navy,True,limit=345)
        pen.text(0,right-3,25+y,str(info[k]['pages'])+' 页正文   →',9.6,teal,True,'right')
        for z,ln in enumerate(notes):pen.text(0,left,y+75+z*17.7,ln,10.3,ink,limit=354,lower=9.2)
        pen.panel(0,421,y+43,122,69,fog)
        pen.text(0,482,y+73,a,17.5,teal,True,'center')
        pen.text(0,482,y+94,b,9,muted,False,'center')
        pen.rule(0,y+135.5)
        pen.jump(0,left,y,width,135,dest[k])
    pen.text(0,left,676,'数据范围',11.9,navy,True)
    for j,q in enumerate([
         '单卡与多卡均以试验节点的厂商 vLLM 为原版。右侧组数取首次对照的三组输入和六类负载，',
         '每组取五个正式批次的吞吐中位数。各章另列按块读流、轮换启动与未达目标的批次。',
         '桌面试验使用隔离图形桌面、真实办公软件和原任务文件判分函数，覆盖 368 项中的 91 项。',
         '实验结果限于所列环境，不能替代采购方第一阶段摸排、完整 OSWorld 测试和指定集群复测。']):
        pen.text(0,left,700+j*17.6,q,10.1,muted,limit=width-5)
    pen.rule(0,786)
    pen.text(0,left,807,'本册保留三个章节各自的页码。实验复核表按章内页码定位。',9.5,muted)
    pen.text(0,right,807,'第十六章量化专题另册',9.5,muted,False,'right')
def verify(result,src,locations,canvas,titles):
    links=canvas.links
    # Link destinations, embedded text, text boxes and byte-for-byte rendered body pixels are independently checked.
    import hashlib
    with pdf.open(result)as d:
        assert len(d)==1+sum(1+len(v)for v in src.values())
        heads=d.get_toc()
        assert len(heads)==len(titles)
        for a,b in zip(heads,titles):assert a==b,(a,b)
        for k,chap in src.items():
            i=locations[k]
            assert len(d[i].get_links())==13
            for j,page in enumerate(chap):
                q=d[i+j+1]
                mask=R(0,52,W+1,842)
                assert q.get_text(clip=mask)==page.get_text(),(k,j)
                assert q.get_pixmap(clip=mask).digest==page.get_pixmap(clip=mask).digest,(k,j)
                assert len(q.get_links())==len(page.get_links())+2,(k,j,len(q.get_links()),len(page.get_links()))
                for ln in page.get_links():
                    if ln['kind']==pdf.LINK_GOTO:assert any(x.get('page',-1)==i+ln['page']+1 for x in q.get_links())
                    elif ln['kind']==pdf.LINK_URI:assert ln['uri']in {x.get('uri')for x in q.get_links()}
        # Validate every new caption, prompt and explanatory sentence in the cover pages.
        strip=lambda s:''.join(s.split())
        rendered={p:strip(d[p].get_text())for p in locations.values()}
        for p,face,details in canvas.actions:
            if face and p in rendered:
                assert strip(details[3])in rendered[p],(p,details[3])
        for p,box,dst in links:
            assert any(x.get('page',-1)==dst and x['from'].intersects(box)for x in d[p].get_links())
        print('checked',len(d),'pages and',len(links),'new links',len(heads),'outline entries',Path(result).stat().st_size)
def bind(outpath,folder=None,proof=False):
    src={};info={};dest={0:0};st=1
    states={11:'release',13:'r13',20:'r16'} if proof else dict.fromkeys(topics,'release')
    for k in topics:
        local=H/str(k)/states[k]
        p=local/'chapter.pdf'if folder is None else next(Path(folder).glob(chapter[k]+'_*.pdf'))
        doc=pdf.open(p)
        assert doc.get_toc()[0][1].startswith(chapter[k])
        src[k]=doc
        rec=json.loads((local/'inspect.json').read_text())
        items=rec['items'];toc=doc.get_toc()
        assert len(rec['toc'])==len(toc)
        dest[k]=st
        info[k]=dict(pages=len(doc),tables=sum(u['kind']=='T'for u in items),figures=sum(u['kind']=='F'for u in items),
                     title=toc[0][1],positions={i['key']:i['p']for i in items if 'key'in i and 'p'in i})
        st+=1+len(doc)
    read={k:json.loads((H/str(k)/'ledger.json').read_bytes())['tables']for k in topics}
    fallback={'pressure13':'longlimit13','scopeall20':'robust91'} if proof else {}
    if proof:
        lead=('三应用交叉试验的 56 对共同交付记录，全程速度提高 131.28%。','原版通过 65 次，优化后 59 次。校验和回退对速度的影响单独列出。')
    else:
        t=read[20]['scopeall20']['rows'][3]
        assert t[0]=='合计'
        lead=(f'两种方式共同通过 {t[3]} 次。含准备与判分，用时由 {t[4]} s 变为 {t[5]} s。',
              f'同题完成速度增幅为 {t[7]}。全部 182 对尝试中，通过次数从 {t[1]} 变为 {t[2]}。')
    result=pdf.open()
    rect=src[11][0].rect
    def blank():result.new_page(width=rect.width,height=rect.height)
    blank()
    painter=Canvas()
    cover(painter,dest,info,lead)
    titles=[[1,'三项专题实测总览',1]]
    labels=[dict(startpage=0,prefix='总览')]
    for k,chap in src.items():
        i=dest[k]
        assert len(result)==i
        blank()
        section(painter,i,k,dest,info[k],fallback)
        labels+=[dict(startpage=i,prefix=str(k)+'-导读'),dict(startpage=i+1,prefix=str(k)+'-',style='D',firstpagenum=1)]
        titles+=[[1,info[k]['title'],i+1],[2,'本章实验导读',i+1]]
        result.insert_pdf(chap,links=True,annots=False,widgets=False)
        titles+=[[a,b,i+1+p]for a,b,p in chap.get_toc()[1:]]
        for j in range(len(chap)):header(painter,i+j+1,k,i)
    painter.draw(result)
    result.set_toc(titles,collapse=2)
    result.set_page_labels(labels)
    result.set_metadata({'title':'真武 810E 推理优化实测（三项专题合订本）','author':'研发项目组','subject':'第十一章、第十三章、第二十章与评审导读'})
    result.save(str(outpath),deflate=True,garbage=4)
    result.close()
    verify(outpath,src,dest,painter,titles)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--proof',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    bind(args.output,args.folder,args.proof)
