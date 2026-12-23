"""Produce an entirely offline visual index. All measurements come from the source ledger and raw files."""
from data import *
from evidence import series
from trial20 import cohort,domain
names={11:'单卡图优化',13:'多卡并行',20:'长上下文与多模态 Agent'}
revs={11:'r14',13:'r11',20:'r13'}
def files(ch,h):
    chapter,title=h.split(' ',1);version='（技术方案修订版）'
    stem=chapter+'_'+title+version
    book=chapter+'_'+names[ch]+'实验复核表'+version
    return {'docx':stem+'.docx','pdf':stem+'.pdf','xlsx':book+'.xlsx'}
def info(ch,proof=False):
    dest=BASE/'typeset'/str(ch)/(revs[ch]if proof else'release')
    data=jo(dest/'inspect.json');h=data['toc'][0][1]
    return dict(files=files(ch,h),title=h,headings=[(y,p) for l,y,p in data['toc'] if l==2],
         items={u['key']:[u['label'],u['text'],u['p']]for u in data['items']if u['kind']in ('T','F')},
         pages=len((dest/'pages.txt').read_text().splitlines()) if (dest/'pages.txt').exists()else max(x.get('p',0)for x in data['items']))
def cases(a,b,phase):
    result=[]
    for x,y,q in zip(grouped(a,phase),grouped(b,phase),pair(a,b,phase),strict=True):
        arr=[]
        for u,v in zip(x,y,strict=True):
            digest=hashlib.sha256(''.join(fields(u['rows'],'q')).encode()).hexdigest()[:18]
            arr.append([u['sec'],v['sec'],mf(u['rows'],'ttft'),mf(v['rows'],'ttft'),digest])
        result.append([*q['key'][:3],arr,q['a'],q['b']])
    return [a,b,phase,result]
def speedlines(ch,proof):
    bag={}
    for n,groupid,l,doc,a,b in series(ch):
        key='orig' if groupid=='首次对照'else'read'
        bag[f'{n}-{key}-{l}']=cases(a,b,doc)
    if not proof:
        for i,n in it.product(range(3),[1]if ch==11 else[2,4,8]):
            for k in [2,3]:
                lab=f'h{n}b{i}m'
                row=cases(lab+'0',lab+str(k),'hold')
                row[-1]=row[-1][-i*2:]+row[-1][:-i*2]
                bag[f'{n}-step{k}-'+'ABC'[i]]=row
    return bag
def answerset(ch,proof):
    bag={}
    for n,a,b in ([(1,'s_ref','s_join2')]if ch==11 else[(2,'t_b45','t_join45'),(4,'q_ref','q_join8'),(8,'ob4b','oj4b')]):
        pairs=[('main',a,b)]
        if not proof:pairs+=[('step3',f'hb{n}q',f'h{n}b2m3')]
        for k,t,u in pairs:
            bag[f'{n}-{k}']=[t,u,*[shift(t,u,f)for f in ('ceval','gsm')]]
    return bag
def clues():
    notes={}
    for name in ('zoom_check','transfer_arguments','fill_check'):
        path=RAW/'desktop'/(name+'.json')
        if not path.exists(): continue
        for r in jo(path):
            if not r['run'].endswith(('_joint','_raw')):continue
            if name=='zoom_check':
                sequence=' → '.join(str(n)+'%'for cmd,n,err in r['actions']if cmd=='zoom')
                s=f"原始缩放为 {r['initial']}%。指令依次为 {sequence}。重新读取工作表时，显示比例为 {r['final']}%。"
            elif name=='fill_check':
                s=f"重新打开工作表，{r['area']} 有 {r['formula_count']} 个公式，报错 {r['errors']} 个。需要填入 28 个公式。"
            elif 'saved_style'in r:
                st=r['saved_style']
                s=f"重新读取第 5 页的文本。黄色文字有 {st['yellow_rgb']} 段，字体名被设成 yellow 的有 {st['yellow_face']} 段。"
            else:
                s='操作参数　'+' → '.join(v[1]+'('+', '.join(map(str,v[2]))+')'for v in r['actions'])
            key=r['run']+'-'+r['id']
            assert key not in notes
            notes[key]=s
    return notes

def compare(proof=False):
    data={}
    def small(r):
        return [r['score'],r['total_s'],r['init_s'],r['judge_sec'],r['rounds'],r['nops'],r['model_s'],r['img_s'],r['exec_s'],r['status'],
            r['run'],r['inhash'][:16],r['outhash'][:16],r['receipt'][:16],
            [[z['ih'],z['oh'],round(z['model_s'],6),[[q['tool'],int(q['err'])]for q in z['ops']]]for z in r['steps']],r.get('file_score')]
    for key,x,y in [('proof','ref','opt'),('cross','raw','joint')]+([]if proof else [('flex','raw','joint'),('scope','raw','joint'),('check','raw','joint')]):
        bucket=[]
        for l in ('ABC'if key=='proof'else'AB'):
            lab=key+l+'_'
            for a,b in cohort(lab+x,lab+y):
                bucket.append([l,a['id'],domain[a['domain']],small(a),small(b)])
        data[key]=bucket
    return data
def inspectors(with_format,with_bound=False):
    """Align a pair of runs by source and the requested serials. Keep leading zeros in text."""
    from formatcheck import classify,reading_pairs,fmtcases,marknames,diagnoses
    def sheet(u,v,basis=None):
        x,y=[{z['serial']:z for z in classify(q,basis)}for q in (u,v)]
        assert x.keys()==y.keys()and len(x)==32
        def detail(k,d):
            w=d[k]
            return [w['digits'],w['category'],w['found']]
        lines=[[z['source'],k,z['ref'],*detail(k,x),*detail(k,y)]for k,z in x.items()]
        return [lines,u['answer'],v['answer']]
    panels=[]
    for i,items in enumerate(reading_pairs()):
        label=('原装载'if i==0 else'精简装载')+' · 调整顺序'
        panels.append([label,'乱序提问','排序提问',[sheet(items[t,n,'shuffled'],items[t,n,'spaced'])for t in (0,1)for n in range(16)]])
    if with_format:
        a,b=fmtcases()
        for k,name in marknames.items():
            panels.append([name+' · 限定格式','自由输出','固定格式',[sheet(a[t,n,k],b[t,n,k])for t in (0,1)for n in range(16)]])
    if with_bound:
        from rangecheck import range_runs,range_service
        a,b=range_runs()
        source=[jo(RAW/'inventory/readingcards.json'),jo(RAW/range_service/'newcards.json')]
        for k,name in marknames.items():
            panels.append([name+' · 限制首位','仅限位数','限制首位',[sheet(a[t,n,k],b[t,n,k],source[t])for t in (0,1)for n in range(16)]])
    return dict(trials=panels,labels=diagnoses)
def overview(target,proof=False):
    bag={ch:info(ch,proof)for ch in names}
    for ch in [11,13]:
        bag[ch]['groups']=speedlines(ch,proof)
        bag[ch]['quality']=answerset(ch,proof)
        if not proof:
            n=1 if ch==11 else 2
            bag[ch]['transfer']=jo(BASE/'typeset'/str(ch)/'ledger.json')['tables']['othertext'+str(ch)]['rows'][1:]
            bag[ch]['small']=[shift(f'x{n}sr',f'x{n}sv',ds)for ds in ('ceval','gsm')]
    bag[20]['trials']=compare(proof)
    if not proof:
        bag[20]['clues']=clues()
        bag[20]['intervals']=jo(BASE/'typeset/20/ledger.json')['tables']['sensitivity20']['rows']
        extra=jo(BASE/'typeset/13/ledger.json')['tables']
        bag[13]['pressure']={k:extra[k]['rows']for k in ('pressure13','serial235','meter235','sortrestore235','digits235','form235','range235')if k in extra}
        if 'sortrestore235'in extra:bag[13]['inspector']=inspectors('form235'in extra,'range235'in extra)
    payload=json.dumps(bag,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    shell=Path(__file__).with_suffix('.html').read_text()
    assert shell.count('@@DATA@@')==1
    target=Path(target)
    target.write_text(shell.replace('@@DATA@@',payload))
    print(target.name,target.stat().st_size)
if __name__=='__main__':
    overview(sys.argv[1],'--proof'in sys.argv)
