"""Embed the fonts used by the chapter to keep Word pagination stable on other systems."""
from pathlib import Path
from lxml import etree as E
from fontTools import subset
from fontTools.ttLib import TTFont
import os, sys, re, zipfile, io, subprocess, uuid, json, hashlib
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
C='{http://schemas.openxmlformats.org/package/2006/content-types}'
P='http://schemas.openxmlformats.org/package/2006/relationships'
z=Path(os.environ['Z'])
doc=z/'chapter.docx'
target=z/'chapter.editable.docx'
def xml(node):return E.tostring(node,encoding='UTF-8',xml_declaration=True,standalone=True)
def lookup(family,style):
    name=family.replace(' ','')[:-2]+'-'+style+'.otf' if family.startswith('Noto')else ''
    if name and (z/name).is_file():return z/name,0
    path,number=subprocess.check_output(['fc-match','--format','%{file}::%{index}',family+':style='+style],text=True).strip().split('::')
    return Path(path),int(number)
def get_font(family,weight,chars,keep_gids=False):
    path,number=lookup(family,weight)
    font=TTFont(path,fontNumber=number,recalcTimestamp=False)
    if font['name'].getDebugName(1)!=family:raise ValueError(('Font unavailable',family,path))
    if font['OS/2'].fsType!=0:raise ValueError('Not configured for embedding '+family)
    if family.startswith('Noto'):
        options=subset.Options()
        options.name_IDs=['*']
        options.name_languages=['*']
        options.layout_features=['*']
        options.recalc_timestamp=False
        options.retain_gids=keep_gids
        options.desubroutinize=True
        sub=subset.Subsetter(options)
        sub.populate(text=chars)
        sub.subset(font)
    b=io.BytesIO();font.save(b)
    return b.getvalue()
def scramble(buf,token):
    key=token.bytes[::-1]
    return bytes(v^key[i%16] for i,v in enumerate(buf[:32]))+buf[32:]
def main():
    files={}
    with zipfile.ZipFile(doc)as src:
        files.update({n:src.read(n)for n in src.namelist()})
    props=E.fromstring(files['docProps/app.xml'])
    body=E.fromstring(files['word/document.xml'])
    txt=' '.join(t.text for t in body.iter(W+'t')if t.text)
    ns=E.QName(props).namespace
    stats={'Pages':len(json.loads((z/'chapter.json').read_text())),'Characters':len(re.sub(r'\s+','',txt)),
           'CharactersWithSpaces':len(txt),'Paragraphs':len(list(body.iter(W+'p'))),
           'Words':len(re.findall('[一-鿿]|[a-zA-Z0-9]+',txt)),'Application':'python-docx','Template':'',
           'AppVersion':'1.0200'}
    for element in list(props):
        key=E.QName(element).localname
        if key in ('Lines','HeadingPairs','TitlesOfParts'):props.remove(element)
        elif key in stats:element.text=str(stats[key])
    files['docProps/app.xml']=xml(props)
    notes=[]
    strings=[]
    for name,raw in files.items():
        if re.fullmatch('word/(document|header[0-9]+|footer[0-9]+).xml',name):
            strings.extend(v.text for v in E.fromstring(raw).iter(W+'t')if v.text)
    chars=''.join(sorted(set(''.join(strings)+''.join(chr(i)for i in range(32,127)))))
    table=E.fromstring(files['word/fontTable.xml'])
    types=E.fromstring(files['[Content_Types].xml'])
    types.insert(0,E.Element(C+'Default',Extension='odttf',ContentType='application/vnd.openxmlformats-officedocument.obfuscatedFont'))
    settings=E.fromstring(files['word/settings.xml'])
    pos=next((i for i,it in enumerate(settings)if it.tag in (W+'defaultTabStop',W+'characterSpacingControl',W+'compat')),0)
    for n,tag in enumerate(['embedTrueTypeFonts','saveSubsetFonts']):
        settings.insert(pos+n,E.Element(W+tag))
    rel=E.Element('{'+P+'}Relationships',nsmap={None:P})
    for family in ['Noto Sans CJK SC','Noto Serif CJK SC','Liberation Sans','Liberation Serif','DejaVu Sans','DejaVu Sans Mono']:
        tag=next((f for f in table.findall(W+'font')if f.get(W+'name')==family),None)
        if tag is None:
            tag=E.SubElement(table,W+'font',{W+'name':family})
            E.SubElement(tag,W+'charset',{W+'val':'86'if family.startswith('Noto')else'00'})
            E.SubElement(tag,W+'family',{W+'val':'modern'if 'Mono'in family else 'roman' if 'Serif'in family else 'swiss'})
            E.SubElement(tag,W+'pitch',{W+'val':'fixed'if 'Mono'in family else'variable'})
        for weight in (['Regular']if 'Mono'in family else['Regular','Bold']):
            raw=get_font(family,weight,chars)
            hashval=hashlib.sha256(raw).hexdigest()
            token=uuid.uuid5(uuid.NAMESPACE_DNS,hashval)
            num=len(rel)+1;item='fonts/font%d.odttf'%num;rid='rId'+str(num)
            typekey='embed'+weight
            E.SubElement(tag,W+typekey,{'{'+R+'}id':rid,W+'fontKey':'{'+str(token).upper()+'}',W+'subsetted':'1'if family.startswith('Noto')else'0'})
            E.SubElement(rel,'{'+P+'}Relationship',Id=rid,Type=R+'/font',Target=item)
            files['word/'+item]=scramble(raw,token)
            notes.append(dict(family=family,weight=weight,bytes=len(raw),sha256=hashval))
            print(family,weight,len(raw),flush=True)
    files['word/_rels/fontTable.xml.rels']=xml(rel)
    files['word/fontTable.xml']=xml(table)
    files['word/settings.xml']=xml(settings)
    files['[Content_Types].xml']=xml(types)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=7)as dst:
        for name,raw in files.items():dst.writestr(name,raw)
    with zipfile.ZipFile(target)as chk:
        if chk.testzip()is not None:raise ValueError('docx')
        for index,link in enumerate(rel):
            node=next(n for n in table.iter()if n.get('{'+R+'}id')==link.get('Id'))
            raw=scramble(chk.read('word/'+link.get('Target')),uuid.UUID(node.get(W+'fontKey')))
            if hashlib.sha256(raw).hexdigest()!=notes[index]['sha256']:raise ValueError('font mismatch')
    (z/'fonts.check.json').write_text(json.dumps(notes,indent=2))
if __name__=='__main__':main()
