"""Export a reflowable manuscript and its figures from the same page records as Word."""
from pathlib import Path
import json,shutil,re
from report import parts,starts,Z,F,pages
def esc(s):
    return str(s).replace('|',chr(92)+'|').replace('\n','<br>')
def manuscript():
    target=Z/'manuscript'
    imgs=target/'figures';imgs.mkdir(exist_ok=True,parents=True)
    meta=json.loads((Z/'chapter.json').read_text())
    out=[];nf=nt=0
    for no,v in sorted(pages.items()):
        index=meta[str(no)]
        token=index['number']
        title=index['title']
        out.append('<a id="p%02d"></a>'%no)
        if no==1:out.append('# 第十六章　'+title)
        else:
            if no==2 or no in starts[2:]:
                section=max(i for i,n in enumerate(starts)if n<=no)
                out.append('## 16.%d　%s'%(section,parts[section]))
            out.append(f'### {token}　{title}')
        for k,a in v['els']:
            if k=='p':out.append(a[0])
            elif k=='sub':out.append('#### '+a[0])
            elif k=='note':out.append(a[0])
            elif k=='eq':out.append('> '+a[0])
            elif k=='call':out.append('> '+a[0])
            elif k=='code':out.append('```bash\n'+'\n'.join(a[0])+'\n```')
            elif k=='jumps':out.append('　·　'.join(f'[{t} {i}](#p{i:02d})'for i,t in a[0]))
            elif k=='ref':
                t,name,url,desc=a
                out.append(f'{t} [{name}]({url})　{desc}')
            elif k=='fig':
                nf+=1
                name,label,_=a
                file='fig-16-%02d.png'%nf
                shutil.copyfile(F/(name+'.png'),imgs/file)
                caption=f'图 16-{nf}　{label}'
                out.append(f'![{caption}](figures/{file})')
                out.append('**'+caption+'**')
            elif k=='table':
                nt+=1
                name,data,width,left,pt=a
                out.append(f'**表 16-{nt}　{name}**')
                rows=[]
                for j,row in enumerate(data):
                    items=list(map(esc,row))
                    if no==2 and j:
                        key=int(re.split('[—–-]',items[-1])[0])
                        items[-1]=f'[{items[-1]}](#p{key:02d})'
                    rows.append('| '+' | '.join(items)+' |')
                    if j==0:rows.append('|'+'|'.join('---'if i in left or i==0 else'---:' for i in range(len(items)))+'|')
                out.append('\n'.join(rows))
            else:raise ValueError(k)
        out.append('**依据**　'+v['src'])
        if no!=2:out.append(f'[返回规范与证据索引](#p02)　·　第 {no} 页')
        if no<72:out.append('---')
    txt='\n\n'.join(out)+'\n'
    assert (nf,nt,len(pages))==(25,49,72)
    assert all(('<a id="'+v+'"></a>')in txt for v in re.findall(r'\(#(p[0-9]+)\)',txt))
    assert len(set(re.findall('figures/([^.]+[.]png)',txt)))==nf
    (target/'第十六章_量化方案.md').write_text(txt,encoding='utf8')
