from pathlib import Path
import sys,os,csv,json
home=Path.cwd()
base=Path(os.environ['ROOT'])
os.environ['Z']=str(home/'graphs')
os.chdir(base/'编排')
from graph import *
for path in Path(os.environ.get('FONTDIR','.')).glob('Noto*CJK-*.otf'):fm.fontManager.addfont(path)
def data(file):
    with (base/'实验'/'derived'/(file+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
ref={}
def out(f,key):
    f.canvas.draw()
    ref[key]=[r.get_text()for r in f.findobj(matplotlib.text.Text)if r.get_visible()and r.get_text()]
    save(f,key)
cache=data('cache')
f,a=plt.subplots(figsize=(9.4,2.6))
f.subplots_adjust(.005,.01,.995,.99)
a.set_xlim(0,14);a.set_ylim(0,4.25);a.set_axis_off()
for x,s in [(2.1,'线性注意力状态'),(5.3,'全注意力层的 KV Cache'),(11.65,'请求占用')]:
    a.text(x,3.7,s,color=c1,weight='bold',fontsize=12,ha='left',va='center')
for k,t in enumerate(['BF16','4 位']):
    entry=cache[k];n=int(entry['blocks']);y=2.23-1.45*k
    a.text(1.70,y+.47,t,color=c1,weight='bold',ha='right',va='center',fontsize=13)
    for i in range(n):
        x=2.05+1.05*i
        a.add_patch(Rectangle((x,y),.96,.94,fc=c4 if i<3 else c2,ec='none'))
        a.text(x+.48,y+.47,str(i+1),fontsize=12,color='white',ha='center',va='center',weight='bold')
    a.text(12.12,y+.47,str(n)+' 块',color=c1,weight='bold',fontsize=14,ha='center',va='center')
a.plot([5.15,5.15],[.61,3.21],color='white',lw=5)
a.plot([5.15,5.15],[.47,3.26],color=c1,lw=.9,ls='--')
a.text(2.06,.08,'两种配置下每个线性注意力组均占 1 块，全注意力组由 6 块减至 2 块。',fontsize=10.8,ha='left',va='bottom',color=c7)
out(f,'blockuse')
def perf(tag):return {tuple(int(r[s])for s in ('B','input','output')):r for r in data('throughput')if r['tag']==tag}
def quali(tag):return {tuple(int(r[s])for s in ('B','input','output')):r for r in data('qualification')if r['tag']==tag}
def main():
 (home/'extra.json').write_text(json.dumps(ref,ensure_ascii=False,indent=1))
vdata=[json.loads(x)for x in (base/'实验/results/vendor.jsonl').read_text().splitlines()]
dims=[1024,2048,4608,8192,16384,32768]
assert len(vdata)==30 and all(i['equal']for i in vdata) and sum(i['m']*i['n']for i in vdata)==4927258624
diff=np.array([[100*(1-i['native']/i['fused'])for i in vdata if i['m']==d]for d in dims]).T
afig,ap=canvas(3.47)
ap.imshow(diff,aspect='auto',cmap=LinearSegmentedColormap.from_list('deep',['#F1F7F7','#A2D8D1','#0B8980','#113D5D']),vmin=8,vmax=33)
ap.set_yticks(range(5),['门控与上投影','前馈下投影','线性注意力输入','Attention 输出','QKV 投影'])
ap.set_xticks(range(6),[str(n)for n in dims])
ap.set_xlabel('输入行数')
for j,row in enumerate(diff):
    for i,n in enumerate(row):ap.text(i,j,f'{n:.2f}%',color='white'if n>=22 else '#0E354D',ha='center',va='center',fontsize=11.7,fontweight="normal")
for q in [1,2,3,4]:ap.axhline(q-.5,linewidth=1.4,c='white')
for q in [1,2,3,4,5]:ap.axvline(q-.5,linewidth=1.4,c='white')
out(afig,'vendorheat')
def finish():
 main()
series=[('INT4 权重，缩放与尺度重估','fit4'),('自适应 INT8，BF16 KV Cache','adapt2'),('自适应 INT8，4 位 KV Cache 与专用读写','both9')]
jobs=[(1,128,128),(1,512,128),(1,2048,64),(1,128,512),(4,128,128),(8,128,128)]
fig,ax=plt.subplots(figsize=(9.4,3.45))
fig.subplots_adjust(.079,.166,.981,.846)
ax.set_axisbelow(True)
ax.set_xlim(-.5,5.5)
ax.set_ylim(-61,69)
ax.set_xticks(np.arange(6),[f'{p} / {s} / {n}' for p,s,n in jobs],fontsize=10.5)
ax.set_yticks([-40,-20,0,20,40,60],['−40%','−20%','0','20%','40%','60%'])
ax.axvline(3.5,color='#CEDCDF',ls=':',lw=1.5,zorder=0)
ax.axhline(0,color=c4,lw=1.1,zorder=0)
grid(ax)
ax.axhline(20,color='#7C5D37',ls=(0,(4,3)),lw=1.3,zorder=0)
ax.set_xlabel('并发数 / 输入 token 数 / 输出 token 数',fontsize=10.3,labelpad=7)
for i,(tag,name) in enumerate(series):
    info=quali(name)
    for n,key in enumerate(jobs):
        assert float(info[key]['ceval'])<.01 and float(info[key]['gsm'])<.01
    val=[float(info[j]['gain'])*100 for j in jobs]
    xx=np.arange(6)+(i-1)*.263
    bars=ax.bar(xx,val,width=.24,color=[c3,c1,c2][i],label=tag)
    for j,(pos,value)in enumerate(zip(xx,val)):
        ax.text(pos,value+(2.1 if value>0 else -1.7),f'{value:.1f}'.replace('-','−'),ha='center',va='bottom'if value>0 else 'top',fontsize=9.2,color=[c3,c1,c2][i])
ax.legend(loc='lower center',bbox_to_anchor=(.485,1.018),ncols=3,fontsize=10.35,handlelength=1.22,columnspacing=1.6,borderaxespad=0)
out(fig,'workloads')
if __name__=='__main__':finish()
