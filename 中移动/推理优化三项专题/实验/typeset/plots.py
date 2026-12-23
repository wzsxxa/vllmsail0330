"""Readable vector-derived plots at the column width used by the engineering report."""
from pathlib import Path
import os,re,textwrap,math
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,patches
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import FuncFormatter,MaxNLocator
from matplotlib.text import Text
from data import fmt
# Prefer the approved files over PDF subsets with the same family name.
preferred={str(f)for f in Path(os.getenv('FONTDIR','.')).glob('Noto*CJK-*.otf')}
for f in sorted(preferred):font_manager.fontManager.addfont(f)
if preferred:font_manager.fontManager.ttflist.sort(key=lambda font:font.fname not in preferred)
N='#173E60';T='#00877E';O='#C46533';P='#7865A8';D='#3F648A';L='#7D93A2';FG='#203E53';FALL='#A94D40'
COL=[N,T,O,P,D,L]
mpl.rcParams.update({'font.family':['Noto Sans CJK SC','DejaVu Sans'],'font.size':10.3,'axes.edgecolor':'#9EB4BD','axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.75,'axes.labelcolor':FG,'text.color':FG,'axes.unicode_minus':True,'xtick.color':FG,'ytick.color':FG,'xtick.major.size':0,
    'ytick.major.size':0,'xtick.major.pad':6,'ytick.major.pad':5,'axes.grid':False,'legend.frameon':False,'legend.fontsize':9.9,'axes.formatter.useoffset':False,
    'lines.solid_capstyle':'round','figure.max_open_warning':0,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
MAP=LinearSegmentedColormap.from_list('marine',['#EFF7F9','#A9DDDB','#42A7A0','#006E72','#153E60'])
DIV=LinearSegmentedColormap.from_list('differential',['#AE4F2B','#F4C0A4','#F7F8F9','#9CD5D1','#016962'])
def nice(x,p):
    if abs(x)<1e-10:return '0'
    return ('−'if x<0 else '')+('%g'%abs(x))
def writefig(doc,key,fig,style,meta,source):
    fig.canvas.draw()
    ts=[t.get_text() for t in fig.findobj(Text) if t.get_text()and t.get_visible()]
    assert not any(re.search(r'\d,\d{3}(?!\d)',s)for s in ts),[key,ts]
    path=doc.output/'graphs/figs';path.mkdir(parents=True,exist_ok=True)
    fig.savefig(path/(key+'.png'),dpi=300,bbox_inches='tight',pad_inches=.07)
    doc.charts[key]={'kind':style,'record':meta,'source':source,'text':ts}
    plt.close(fig)
def frame(ax,unit,grid='y'):
    ax.set_axisbelow(True);ax.grid(axis=grid,color='#DBE5E9',lw=.68)
    if grid=='y':
        ax.set_ylabel(unit,labelpad=9);a=ax.yaxis
    else:ax.set_xlabel(unit,labelpad=7);a=ax.xaxis
    a.set_major_formatter(FuncFormatter(nice))
    a.set_major_locator(MaxNLocator(6))
def legend(ax,items,ncol=None):
    if len(items)>1:
        n=ncol or min(4,len(items))
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.012),borderaxespad=0,ncol=n,handlelength=1.7,handletextpad=.48,columnspacing=1.5)
def plot(doc,key,x,series,unit,source='',style='bar',height=3.12,base=None,limit=None,xlabel='',fmtvalue=None,ncol=0,colors=None,rot=0,ref=None,zoom=False,ls=None,notes=None):
    colors=colors or COL;fig,ax=plt.subplots(figsize=(7.55,height));frame(ax,unit)
    p=np.arange(len(x));n=len(series)
    data=[];peak=0
    for i,(label,v)in enumerate(series.items()):
        assert len(x)==len(v),(key,label,len(x),len(v))
        c=colors[i%len(colors)]
        data.append([label,*list(v)])
        if style=='line':
            ax.plot(p,v,label=label,color=c,marker='osD^v<>P'[i%8],markersize=5.8,linewidth=1.95,markeredgewidth=.6,markeredgecolor='white',linestyle=ls[i]if ls else '-')
        if style=='bar':
            w=.77/n
            bars=ax.bar(p+(i-(n-1)*.5)*w,v,label=label,color=c,width=w*.92,zorder=3)
            if fmtvalue is not None:
                ax.bar_label(bars,labels=[fmt(strval,fmtvalue)for strval in v],padding=2.4,fontsize=9.1)
        if style=='stack':
            bottom=np.zeros(len(p))if i==0 else bottom+np.array(data[-2][1:])
            ax.bar(p,v,bottom=bottom,label=label,color=c,width=.64,zorder=3)
    ax.set_xticks(p,x,rotation=rot)
    if xlabel:ax.set_xlabel(xlabel,labelpad=8.5)
    if base is not None:
        ax.axhline(base,lw=1.3,color=FALL,ls=(0,(4,2)),label=ref or None,zorder=2)
    if limit is not None:ax.set_ylim(limit)
    elif not zoom:
        a,b=ax.get_ylim()
        if a>=0:ax.set_ylim(0,b*(1.12 if fmtvalue is not None else 1.04))
        elif fmtvalue is not None:ax.set_ylim(a*1.17,b*1.11)
        if a<0:ax.axhline(0,lw=.9,color='#88A0AD')
    if notes:
        for idx,y,label in notes:
            ax.annotate(label,(idx,y),xytext=(4,9),textcoords='offset points',fontsize=9.3,color=N)
    legend(ax,[*series,*([ref]if ref else [])],ncol)
    writefig(doc,key,fig,style,{'ticks':list(x),'unit':unit,'series':data},source)
def heat(doc,key,labels,cols,arr,source='',dec=1,unit='',div=False,lo=None,hi=None,height=None,reverse=False,formatter=None):
    v=np.array(arr,dtype=float);ny,nx=v.shape
    assert ny==len(labels)and nx==len(cols)
    fig,ax=plt.subplots(figsize=(7.4,height or max(1.85,ny*.398)))
    lo=v.min()if lo is None else lo;hi=v.max()if hi is None else hi
    cmap=DIV if div else MAP
    if reverse:cmap=cmap.reversed()
    if div:lo=min(lo,-.00001);hi=max(hi,.00001);opts={'norm':TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi)}
    else:opts={'vmin':lo,'vmax':hi}
    im=ax.imshow(v,aspect='auto',cmap=cmap,interpolation='none',**opts)
    for i in range(ny):
        for j in range(nx):
            c=im.cmap(im.norm(v[i,j]))
            co='white'if .299*c[0]+.587*c[1]+.114*c[2]<.57 else '#143249'
            mark=formatter(v[i,j])if formatter else fmt(v[i,j],dec).replace('-','−')+unit
            ax.text(j,i,mark,ha='center',va='center',fontsize=10 if nx<=7 else 9.5,color=co)
    ax.set_yticks(np.arange(ny),labels);ax.set_xticks(np.arange(nx),cols);ax.xaxis.tick_top()
    ax.set_xticks(np.arange(nx+1)-.5,minor=True);ax.set_yticks(np.arange(ny+1)-.5,minor=True)
    ax.tick_params(which='minor',bottom=False,left=False,top=False);ax.grid(which='minor',color='white',lw=1.7)
    for sp in ax.spines.values():sp.set_visible(False)
    writefig(doc,key,fig,'matrix',{'labels':labels,'cols':cols,'v':v.tolist(),'unit':unit},source)
def flow(doc,key,rows,source='',height=None):
    n=len(rows);k=len(rows[0])-1;assert all(len(v)==k+1 for v in rows)
    fig,ax=plt.subplots(figsize=(8.25,height or .72*n+.06));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,n)
    x0=.153;sp=.026
    step=(1-x0+sp)/k
    for row,values in enumerate(rows):
        first,*blocks=values;y=n-row-.5;c=[N,T,N,T,N][row%5]
        pale='#EBF2F6' if c==N else '#E6F5F2'
        ax.text(.004,y,first,ha='left',va='center',fontsize=10.1,color=c,weight='bold',linespacing=1.3)
        for j,val in enumerate(blocks):
            x=x0+j*step;w=step-sp
            ax.add_patch(patches.Rectangle((x,y-.394),w,.788,lw=.76,edgecolor=c if j==k-1 else '#CCDCE1',facecolor=c if j==k-1 else pale))
            ax.text(x+w/2,y,val,ha='center',va='center',fontsize=9.9,color='white'if j==k-1 else FG,linespacing=1.38)
            if j+1<k:ax.annotate('',xy=(x+w+sp*.99,y),xytext=(x+w,y),arrowprops=dict(arrowstyle='-|>',lw=1.15,color=c,shrinkA=0,shrinkB=0,mutation_scale=9))
    writefig(doc,key,fig,'process',rows,source)
