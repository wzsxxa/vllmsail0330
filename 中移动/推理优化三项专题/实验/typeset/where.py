import pymupdf as f,sys,json,re,unicodedata,collections,zipfile
from pathlib import Path
from lxml import etree as E
def norm(s):return re.sub(r'\s|\u200b|\xad|\u2060','',unicodedata.normalize('NFKC',s)).replace('−','-').replace('‐','-').replace('‑','-')
def run(folder,fn='chapter'):
 z=Path(folder);pdf=f.open(z/(fn+'.pdf'));data=json.loads((z/'layout.json').read_text())
 body=[];heights=[];missing=[];pages=[]
 for i,p in enumerate(pdf,1):
  raw=p.get_text('dict',flags=0)['blocks']
  runs=[s for b in raw if b['type']==0 for l in b['lines'] for s in l['spans'] if s['bbox'][1]<791 and s['text'].strip()]
  text=norm(''.join(s['text']for s in runs))
  pages.append(text)
  boxes=[s['bbox']for s in runs]+[v['bbox']for v in p.get_image_info()]
  h=round(max([0]+[a[3]for a in boxes]));heights.append(h)
  body.append([i,h,len(text),text[:25],text[-19:]])
 whole=''.join(pages)
 for it in data:
    if it['kind']=='E':continue
    if it['kind']=='T':
        for y,row in enumerate(it['rows']):
            for x,cell in enumerate(row):
                if norm(cell)not in whole:missing.append((it['key'],y,x,cell[:50]))
    txt=norm(it['label']+'    '+it['text'] if it['kind']=='F' else it['printed'])
    if txt not in whole:
        missing.append((it['key'],txt[:48]))
        txt=txt[:14]
    loc=whole.find(txt)
    if loc>=0:it['p']=next(i for i in range(1,len(pdf)+1)if len(''.join(pages[:i]))>loc)
 toc=pdf.get_toc()
 print('PDF pages',len(pdf),'chars',len(whole),'headings',len(toc),'links',sum(len(p.get_links())for p in pdf),'figs',sum(len(p.get_image_info())for p in pdf))
 print('H2',[(x[2],x[1].split()[0])for x in toc if x[0]==2])
 print('Missing strings:',len(missing),missing[:3])
 print('Below 610:',[(b[0],b[1]) for b in body[:-1] if b[1]<610],'last',heights[-1], 'commas',re.findall(r'\d,\d{3}',whole)[:5])
 (z/'pages.txt').write_text('\n'.join(f'{i:2}  {h:3}pt {n:4} {s} ... {e}' for i,h,n,s,e in body))
 (z/'inspect.json').write_text(json.dumps(dict(missing=missing,items=data,toc=toc),indent=1,ensure_ascii=False))
if __name__=='__main__':run(*sys.argv[1:])
