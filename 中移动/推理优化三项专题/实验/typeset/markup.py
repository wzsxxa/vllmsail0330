"""Export full text, native data tables, display math, citations and original figure PNGs.

Use the finalized Word media rather than screen captures or fresh charts. Only the
standard library is required. The body comes from the same object index as the PDF.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
from html import escape
import re, sys, json, zipfile

BASE=Path(__file__).resolve().parent
def read(p):
    return json.loads(Path(p).read_bytes())

def literal(s):
    # Accept ordinary Latin names and CJK characters without interpreting a formula.
    s=re.sub(r'[\u3400-\u9fff]+',lambda m:r'\text{'+m[0]+'}',s)
    s=re.sub(r'\b(min|max)\b',lambda m:'\\'+m[0]+' ',s)
    s=re.sub(r'(?<![a-zA-Z])(TPOT|SiLU|concat|F1)(?![a-zA-Z])',lambda m:r'\mathrm{'+m[0]+'}',s)
    symbols={'%':r'\%','⊙':r'\odot ','L̄':r'\bar L','∑':r'\sum ','×':r'\times ',
             'ᵀ':'^{T}','₁':'_{1}','₂':'_{2}','ₚ':'_{p}','ε':r'\varepsilon ',
             'γ':r'\gamma ','α':r'\alpha ','≤':r'\le ','≠':r'\ne ','‖':r'\Vert ',
             '⌊':r'\lfloor ','⌋':r'\rfloor ','⌈':r'\lceil ','⌉':r'\rceil ',
             '〈':r'\langle ','〉':r'\rangle ','−':'-','（':'(','）':')','，':',',
             '…':r'\cdots ','　　　':r'\qquad '}
    for a,b in symbols.items():s=s.replace(a,b)
    return s

def math(s):
    pieces=[]
    while '{'in s:
        start=s.index('{')
        pieces.append(literal(s[:start]))
        words=[];j=start+1;depth=0
        for i in range(j,len(s)):
            if s[i]=='{':depth+=1
            elif s[i]=='}':
                if not depth:
                    words.append(s[j:i])
                    break
                depth-=1
            elif s[i]=='|' and not depth:
                words.append(s[j:i]);j=i+1
        else:raise ValueError(s)
        mode,x,y=words
        a,b='{'+math(x)+'}','{'+math(y)+'}'
        pieces.append({'f':r'\frac'+a+b,'sup':a+'^'+b,'sub':a+'_'+b}[mode])
        s=s[i+1:]
    return ''.join(pieces)+literal(s)


def pictures(path):
    keep={}
    with zipfile.ZipFile(path)as z:
        rel={u.get('Id'):u.get('Target')for u in ET.fromstring(z.read('word/_rels/document.xml.rels'))}
        for drawing in ET.fromstring(z.read('word/document.xml')).findall('.//{*}inline'):
            title=drawing.find('{*}docPr').get('descr')
            key,=[v for k,v in drawing.find('.//{*}blip').attrib.items()if k.endswith('}embed')]
            blob=z.read('word/'+rel[key])
            assert blob.startswith(b'\x89PNG') and title not in keep
            keep[title]=blob
    return keep


def table(rows):
    def row(cells):
        return '| '+' | '.join(escape(str(t),quote=False).replace('|',r'\|').replace('\n','<br>')for t in cells)+' |'
    return '\n'.join(map(row,[rows[0],['---']*len(rows[0]),*rows[1:]]))


def write_one(dest,ch,edition='release'):
    directory=BASE/str(ch)
    folder=directory/edition
    data=read(folder/'inspect.json')
    links=read(directory/'links.json')
    index=data['items']
    refs={a['key']:a['label']for a in index if a['label']}
    anchors={s:'ref-'+str(ch)+'-'+s.lower()for s in refs}
    assert len(set(anchors.values()))==len(refs)
    title=data['toc'][0][1]
    pictureset=pictures(folder/'chapter.docx')
    synopsis=['# '+title]
    def inline(c):
        t=c['text']
        t=re.sub(r'\[\[(\w+)\]\]',lambda m:'['+refs[m[1]]+'](#'+anchors[m[1]]+')',t)
        t=re.sub(r'\[(\w+)\|([^\]]+)\]',lambda m:'['+m[2]+']('+links[m[1]]+')',t)
        assert '[['not in t and ']]' not in t
        plain=re.sub(r'\[([^]]+)\]\([^)]+\)',r'\1',t).replace('**','')
        assert ''.join(plain.split())==''.join(c['printed'].split()),(c['key'],plain[:50])
        return t
    synopsis.append('\n'.join('- ['+a['label']+'　'+a['text']+'](#'+anchors[a['key']]+')'
                             for a in index if a['kind']=='h2'))
    assets=dest/'figures'/str(ch)
    assets.mkdir(parents=True,exist_ok=True)
    for part in index:
        k=part['kind'];id=part['key']
        caption=part['label']+' '+part['text']
        if id in refs:synopsis.append('<a id="'+anchors[id]+'"></a>')
        if k=='p':synopsis.append(inline(part))
        elif k=='E':synopsis.append('$$\n'+math(part['text'])+'\n$$')
        elif k in ('h2','h3'):synopsis.append('#'*int(k[1])+' '+caption)
        elif k=='T':
            synopsis.append('**'+caption+'**')
            synopsis.append(table(part['rows']))
        elif k=='F':
            img=assets/(part['label'].split()[-1]+'.png')
            img.write_bytes(pictureset.pop(caption))
            synopsis.append('!['+caption+']('+img.relative_to(dest).as_posix()+')')
            synopsis.append('**'+caption+'**')
        else:raise ValueError(k)
    assert not pictureset and all(len(t)>0 for t in synopsis)
    file=dest/(title.replace(' ','_',1)+'.md')
    file.write_text('\n\n'.join(synopsis)+'\n')
    print(file.name,file.stat().st_size,len(refs),'个定位点')
    return file

if __name__=='__main__':
    for ch in (sys.argv[2:]or ['11','13','20']):write_one(Path(sys.argv[1]),ch)
