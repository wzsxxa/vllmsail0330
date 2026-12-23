"""Cross-check all cached formulas against a separate spreadsheet engine. Supports XML worksheet order changes."""
import zipfile,json,re,math,sys,collections,posixpath
from pathlib import Path
from lxml import etree as et
S='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
R='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
def tables(z):
    w=et.fromstring(z.read('xl/workbook.xml'))
    rel=et.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    link={t.get('Id'):posixpath.normpath(posixpath.join('xl',t.get('Target'))).lstrip('/')for t in rel}
    return {s.get('name'):link[s.get(R+'id')]for s in w.iter(S+'sheet')}
def cellvalue(s,strings):
    k=s.get('t','n');v=s.findtext(S+'v')
    if k=='s':return strings[int(v)]
    if k=='inlineStr':return ''.join(s.itertext())
    if k=='n'and v is not None:return float(v)
    return v
def shared(z):
    if 'xl/sharedStrings.xml' not in z.namelist():return []
    root=et.fromstring(z.read('xl/sharedStrings.xml'))
    return [''.join(t.text or ''for t in e.iter(S+'t'))for e in root.iter(S+'si')]
def check(folder):
    folder=Path(folder)
    a=zipfile.ZipFile(folder/'evidence.xlsx');b=zipfile.ZipFile(folder/'preview/evidence.xlsx')
    assert not a.testzip()and not b.testzip()
    sheet1=tables(a);sheet2=tables(b);assert set(sheet1)==set(sheet2)
    src=shared(a);target=shared(b)
    rows=collections.Counter()
    bad=[];moves=[];details=[];numbers={}
    for name,f in sheet1.items():
        A=et.fromstring(a.read(f));B=et.fromstring(b.read(sheet2[name]))
        res={c.get('r'):cellvalue(c,target)for c in B.iter(S+'c') if c.find(S+'v')is not None}
        assert not any(c.get('t')=='e'for c in A.iter(S+'c')),name
        for c in B.iter(S+'c'):
            if c.get('t')=='e':bad.append((name,c.get('r'),'error',c.findtext(S+'v')))
        for h in A.iter(S+'hyperlink'):
            loc=h.get('location','')
            m=re.fullmatch(r"'([^']+)'!([A-Z]+\d+)",loc)
            assert m and m[1]in sheet1,(name,loc)
            moves.append((name,h.get('ref'),m[1],m[2]))
        for c in A.iter(S+'c'):
            label=c.get('r')
            val=cellvalue(c,src)
            if val is not None:numbers[name,label]=val
            if c.find(S+'f')is None:continue
            rows[name]+=1
            copy=res.get(label)
            if not (isinstance(val,(float,int))and isinstance(copy,(float,int))and math.isclose(copy,val,rel_tol=3e-9,abs_tol=2e-7)):
                bad.append((name,label,val,copy))
    for n,fr,nm,col in moves:
        if (nm,col)not in numbers:
            bad.append(('link to absent cell',n,fr,nm,col))
        if n=='图表定位'and int(fr[1:])>4 and fr.startswith('A'):
            st=numbers[n,fr];caption=str(numbers.get((nm,col)))
            if st not in caption:bad.append(('incorrect location',st,nm,col,caption[:45]))
            details.append([st,int(numbers[n,'B'+fr[1:]])])
    wanted=json.loads((folder/'inspect.json').read_text())['items']
    expected=[[w['label'],w['p']]for w in wanted if w['kind']in('F','T')]
    assert details==expected,(len(details),len(expected))
    counts=json.loads((folder/'bookcheck.json').read_text())['count']
    chartfiles=[x for x in a.namelist()if re.fullmatch(r'xl/charts/chart\d+.xml',x)]
    for file in chartfiles:
        doc=et.fromstring(a.read(file))
        for ser in doc.findall('.//{*}ser'):
            v=ser.find('{*}val/{*}numRef')
            formula=v.findtext('{*}f')
            addr=re.fullmatch(r"'?([^']+?)'?!\$([A-Z]+)\$([0-9]+):\$\2\$([0-9]+)",formula)
            assert addr,(file,formula)
            vals=[float(z.text)for z in v.findall('{*}numCache/{*}pt/{*}v')]
            cmp=[numbers[addr[1],addr[2]+str(i)]for i in range(int(addr[3]),int(addr[4])+1)]
            assert len(vals)==len(cmp) and all(math.isclose(a,b,abs_tol=1e-10)for a,b in zip(vals,cmp)),(file,formula,vals,cmp)
    result=dict(sheets=len(sheet1),charts=len(chartfiles),data_rows=sum(counts.values()),formulas=sum(rows.values()),formula_sheet_counts=rows,links=len(moves),graphic_entries=len(expected),discrepancies=len(bad))
    print('results',result)
    if bad:print('errors',bad[:6]);raise RuntimeError('recalculation, chart or internal link mismatch')
    (folder/'workbook.check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result
if __name__=='__main__':check(sys.argv[1])
