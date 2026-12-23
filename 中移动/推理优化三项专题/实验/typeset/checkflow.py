"""Verify text continuity at page boundaries, locate small layout defects and caption windows."""
from pathlib import Path
from where import norm
import sys,json,pymupdf as ff,re,collections,difflib
def run(folder):
    path=Path(folder)
    pdf=ff.open(path/'chapter.pdf')
    info=json.loads((path/'inspect.json').read_text())
    pages=[]
    for page in pdf:
        raw=page.get_text('dict',flags=0)['blocks']
        runs=[s for b in raw if b['type']==0 for l in b['lines']for s in l['spans']if s['bbox'][1]<791 and s['text'].strip()]
        pages.append(norm(''.join(s['text']for s in runs)))
    whole=''.join(pages)
    messages={}
    for row in info['missing']:
        key=row[0];item=next(x for x in info['items']if x['key']==key)
        raw=norm(item['printed'])
        off=max([i for i in range(1,len(raw)+1)if whole.find(raw[:i])!=-1]+[0])
        x=whole.find(raw[:off])
        if x<0:continue
        loc=next((i+1 for i in range(len(pages))if len(''.join(pages[:i+1]))>x+off),None)
        here=whole[x:x+len(raw)+10]
        score=difflib.SequenceMatcher(None,raw,here,autojunk=False)
        pathdiff=[]
        for op,a,b,c,d in score.get_opcodes():
            if op!='equal'and a!=len(raw):
                pathdiff.append([op,a,raw[a:b][:60],here[c:d][:60]])
        print(key,'p',loc,off,raw[max(0,off-8):off+14],here[max(0,off-8):off+14],pathdiff[:5])
        messages[key]=dict(page=loc,diff=pathdiff)
    ps=info['items']
    for i,p in enumerate(ps[:-1]):
        if p['kind']in ('h2','h3') and p.get('p')!=ps[i+1].get('p'):
            print('hanging',p['key'],p.get('p'))
    bad=[]
    for n,p in enumerate(pdf,1):
        spans=[s for b in p.get_text('dict',flags=0)['blocks']if b['type']==0 for l in b['lines']for s in l['spans']if s['text'].strip()]
        for s in spans:
            a,b,c,d=s['bbox']
            if c>556 or a<40 or d>820 or '\ufffd'in s['text']:bad.append((n,s['text'][:16],[round(z)for z in (a,b,c,d)]))
    print('margins',len(bad),bad[:2])
    (path/'flow.json').write_text(json.dumps(dict(missing=messages,overflow=bad),ensure_ascii=False,indent=1))
if __name__=='__main__':run(sys.argv[1])
