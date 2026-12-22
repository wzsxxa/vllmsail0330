from report import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle,FancyArrowPatch,FancyBboxPatch
for f in Z.glob('*.otf'):fm.fontManager.addfont(f)
c1,c2,c3,c4,c5,c6='#163D5B','#05877D','#C46430','#718FA5','#CBC0A5','#C8DDDF'
c7='#526578'
palette=[c1,c2,c3,c4,c5,c6]
matplotlib.rcParams.update({'font.family':'Noto Sans CJK SC','font.size':10.7,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'axes.labelcolor':c1,'text.color':c1,'xtick.color':c7,'ytick.color':c7,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'axes.titleweight':'bold','axes.titlelocation':'left','savefig.facecolor':'white'})
def canvas(h=3.65):
    return plt.subplots(figsize=(9.4,h),layout='constrained')
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=260);plt.close(fig)
def grid(a,axis='y'):a.grid(axis=axis,color='#E1E9EB',linewidth=.85)
def lines(name,x,sets,yl='',h=3.5,labels=None,shade=None):
    f,a=canvas(h);grid(a)
    for i,(tag,y) in enumerate(sets):
        a.plot(x,y,color=palette[i],label=tag,marker='o' if len(x)<=16 else None,markersize=4.5,linewidth=2)
    if labels is not None:a.set_xticks(x,labels)
    if shade is not None:a.axhline(shade,color=c3,ls='--',lw=1.4)
    a.set_ylabel(yl);a.margins(x=.03,y=.18)
    a.legend(ncols=min(4,len(sets)),loc='lower center',bbox_to_anchor=(.5,1.0),fontsize=10.5)
    save(f,name)
def bars(name,cats,sets,yl='',fmt='.1f',h=3.5,limit=None,flat=False):
    f,a=canvas(h);grid(a)
    x=np.arange(len(cats));w=.72/len(sets)
    for i,(tag,y) in enumerate(sets):
        colors=([c1 if j%2==0 else c2 for j in range(len(y))] if flat else palette[i])
        b=a.bar(x+w*(i-(len(sets)-1)/2),y,w*.92,color=colors,label=tag)
        if fmt:a.bar_label(b,labels=[format(v,fmt) for v in y],fontsize=9.8,padding=3)
    if limit is not None:a.axhline(limit,color=c3,ls='--',lw=1.3)
    if min(min(k[1]) for k in sets)<0:a.axhline(0,color=c4,lw=1)
    a.set_xticks(x,cats);a.margins(y=.22,x=.026)
    if yl:a.set_ylabel(yl)
    if len(sets)>1:a.legend(ncols=len(sets),loc='lower center',bbox_to_anchor=(.5,1.0),fontsize=10.7)
    save(f,name)
def heat(name,x,y,z,fmt='.1f',h=3.5):
    f,a=canvas(h)
    data=np.array(z)
    cm=LinearSegmentedColormap.from_list('deep',['#EDF6F6','#9DCED0','#0C7A7B','#113C58'])
    im=a.imshow(data,cmap=cm,aspect='auto')
    a.set_xticks(range(len(x)),x);a.set_yticks(range(len(y)),y)
    if fmt:
        for i in range(len(y)):
            for j in range(len(x)):
                a.text(j,i,format(data[i,j],fmt),ha='center',va='center',fontsize=9.6,color='white' if im.norm(data[i,j])>.60 else c1)
    else:f.colorbar(im,ax=a,shrink=.88)
    a.set_xticks(np.arange(len(x)+1)-.5,minor=True);a.set_yticks(np.arange(len(y)+1)-.5,minor=True)
    a.grid(which="minor",color='white',lw=1.5);a.tick_params(which='minor',size=0)
    save(f,name)
def schema(name,chains,h=3.2):
    f=plt.figure(figsize=(9.4,h));a=f.add_axes([0,0,1,1]);a.axis('off')
    a.set_xlim(0,100);a.set_ylim(0,100)
    nr=len(chains);step=94/nr
    for i,(key,cells) in enumerate(chains):
        y=97-(i+.5)*step
        a.text(.6,y,key,ha='left',va='center',color=c1 if i%2==0 else c2,fontsize=11.9,fontweight='bold',linespacing=1.35)
        width=(85-(len(cells)-1)*3)/len(cells)
        for j,cell in enumerate(cells):
            x=14+j*(width+3)
            color=c1 if i%2==0 else c2
            end=j==len(cells)-1
            a.add_patch(Rectangle((x,y-step*.405),width,step*.81,lw=.9,facecolor=color if end else ('#EDF3F7' if i%2==0 else '#E8F5F2'),edgecolor=color if end else '#CBDADA'))
            a.text(x+width/2,y,cell,color='white' if end else c1,ha='center',va='center',fontsize=11.2,linespacing=1.35)
            if j:a.annotate('',(x-.2,y),(x-2.95,y),arrowprops={'arrowstyle':'-|>','color':color,'lw':1.25,'shrinkA':0,'shrinkB':0})
    save(f,name)
def share(name,cats,groups,h=3.6):
    f,a=canvas(h);y=np.arange(len(cats));left=np.zeros(len(y))
    for i,(tag,vs) in enumerate(groups):
        a.barh(y,vs,.60,left=left,color=palette[i],label=tag)
        for l,t,v in zip(left,y,vs):
            if v>7:a.text(l+v/2,t,f'{v:.1f}%',ha='center',va='center',color='white',fontsize=10.5)
        left+=np.array(vs)
    a.set_yticks(y,cats);a.invert_yaxis();a.set_xlim(0,100);a.set_xticks([])
    a.legend(ncols=len(groups),loc='lower center',bbox_to_anchor=(.5,.98));save(f,name)
