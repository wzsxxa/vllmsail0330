from pathlib import Path
import os,sys,re,importlib,json
from lang16 import standard
here=Path.cwd()
out=here/'graphs'
out.mkdir(exist_ok=True)
os.environ['Z']=str(out)
os.chdir(Path(os.environ['ROOT'])/'编排')
import graph,matplotlib
from matplotlib import font_manager as fm
for f in Path(os.environ.get('FONTDIR','.')).glob('Noto*CJK-*.otf'):fm.fontManager.addfont(f)
save=graph.save
log={}
def convert(s):
        s=str(s) if s is not None else ""
        s=re.sub(r'(?<=\d),(?=\d{3}(?!\d))','',s)
        for a,b in [('BF16 基线','未量化模型（BF16）'),('W8','INT8'),('W4','INT4'),('16 束','16 个线程束'),('8 束','8 个线程束'),('4 束','4 个线程束')]:
            s=s.replace(a,b)
        s=standard(s)
        for a,b in [('双端，无修正','K、V 均量化'),('双端，已修正','修正 K 范数'),('双端，V 分四组','V 分四组并修正 K'),('查码本、修正长度','查码本、修正范数'),('存储码字和长度','存储索引和范数'),('固定版本','固定配置'),('取低四位','取低 4 位'),('取高四位','取高 4 位'),('按行数切换精度','自适应 INT8')]:
            s=s.replace(a,b)
        return s
def clean(fig,name):
    from matplotlib.ticker import FuncFormatter,FixedFormatter
    fig.canvas.draw()
    texts=[]
    for a in fig.axes:
        for ax in (a.xaxis,a.yaxis):
            formatter=ax.get_major_formatter()
            if isinstance(formatter,(FuncFormatter,FixedFormatter)):
                ax.set_major_formatter(FuncFormatter(lambda x,p,old=formatter:convert(old(x,p))))
    for it in fig.findobj(matplotlib.text.Text):
        s=convert(it.get_text())
        it.set_text(s)
    fig.canvas.draw()
    for it in fig.findobj(matplotlib.text.Text):
        s=it.get_text()
        if it.get_visible() and s:texts.append(s)
        assert not (re.search(r"(?<=\d),(?=\d{3}\b)",s) or "词元" in s or "键值" in s or "基线" in s),[name,s]
    log[name]=texts
    save(fig,name)
graph.save=clean
for n in range(1,10):
    m=importlib.import_module('s%02d'%n)
    getattr(m,'section%d'%n)()
(here/'graphs.json').write_text(json.dumps(log,ensure_ascii=False,indent=1))
print('generated',len(log))
