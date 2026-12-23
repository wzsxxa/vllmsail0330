"""Bounded, general office operations against the open document. No file names or executable code are accepted."""
import re,math,hashlib,collections
from bridge import prop,uno
import bridge as br
from com.sun.star.style import LineSpacing
class BadAction(ValueError):pass
def require(v,why):
    if not v:raise BadAction(why)
def integer(v,a,b):
    v=int(v);require(a<=v<=b,'integer outside allowed range');return v
def letter(x):
    s=''
    while x>0:
        x,i=divmod(x-1,26);s=chr(65+i)+s
    return s
def number(x):
    n=0
    for c in x:n=n*26+ord(c)-64
    return n
def formula(s):
    require(isinstance(s,str)and s.startswith('=')and len(s)<500,'formula must begin with =')
    require(not re.search(r'[:]{2}|[/\\][/\\]|[|#@{}\[\]~]|file:|https?:|\.exe|\b(?:DDE|WEBSERVICE|HYPERLINK|FILTERXML|IMAGE|RTD|CALL|REGISTER|EXEC|EVALUATE|INDIRECT|CELL|INFO|MACRO|SCRIPT|EXTENSION|SQL\.REQUEST|VBA|SHELL)\s*\(',s,re.I),'external operation not allowed')
    for name in re.findall(r'(?i)(?:^|[^A-Z0-9_])([A-Z_][A-Z0-9_.]*)\s*\(',s.upper()):
        require(name in ('IF','IFS','SUM','ROUND','ROUNDUP','ROUNDDOWN','ABS','COUNT','COUNTA','COUNTIF','COUNTIFS','SUMIF','SUMIFS','MAX','MIN','AVERAGE','PRODUCT','CONCATENATE','TEXT','LEFT','RIGHT','MID','FIND','SEARCH','SUBSTITUTE','LEN','LOWER','UPPER','TRIM','REPLACE','VALUE','PROPER','ROW','COLUMN','ROWS','COLUMNS','INDEX','MATCH','VLOOKUP','HLOOKUP','IFERROR','AND','OR','NOT','ISBLANK','ISNUMBER','ISERROR','MOD','YEAR','DAY','MONTH','EDATE','TIME','DATE','TODAY','DATEDIF','CONCAT','CHAR','COUNTA','TRANSPOSE','AVERAGEIF','RANK','WEEKDAY','INT','MAXIFS','MINIFS','RATE','FV','NPV','PMT','SIN','SQRT','POWER','CEILING','FLOOR','SMALL','LARGE','STDEV','MEDIAN','RANK.EQ','SUMPRODUCT','EOMONTH','NPER','VLOOKUP','MROUND','CLEAN'),"function not permitted "+name)
    return s
def kind(d):
    if d.supportsService('com.sun.star.text.TextDocument'):return 'Writer'
    if d.supportsService('com.sun.star.sheet.SpreadsheetDocument'):return 'Calc'
    raise BadAction('Unsupported file type')
class Editor:
    def __init__(self,d):
        self.d=d
        self.kind=kind(d);self.targets=[]
        self.v=d.CurrentController;self.selection='none';self.count=0;self.saved=False
        self.active=None
        if self.kind=='Calc':self.active=self.v.ActiveSheet
    def brief(self):
        if self.kind=='Writer':
            return dict(application=self.kind,paragraphs=len(self.paras()),tables=self.d.TextTables.Count,selection=self.selection)
        sheet=self.active
        sel=self.v.getSelection()
        summary=[]
        for name in self.d.Sheets.ElementNames[:12]:
            sh=self.d.Sheets.getByName(name)
            z=sh.createCursor();z.gotoEndOfUsedArea(True);p=z.RangeAddress
            summary.append(name+'!A1:'+letter(p.EndColumn+1)+str(p.EndRow+1))
        return dict(application=self.kind,sheets=summary,active=sheet.Name,selection=self.selection)
    def paras(self):
        e=self.d.Text.createEnumeration();a=[]
        while e.hasMoreElements():
            p=e.nextElement()
            if p.supportsService('com.sun.star.text.Paragraph'):a.append(p)
            if len(a)>1600:break
        return a
    def selecttext(self,args):
        d=self.d;choice=str(args[0]).lower()
        a=[]
        if choice=='all':
            c=d.Text.createTextCursor();c.gotoStart(False);c.gotoEnd(True);a=[c]
        elif choice=='paragraph':
            ps=self.paras();i=int(args[1]);j=int(args[2]) if len(args)>2 else i
            if i<0:i=len(ps)+i+1
            if j<0:j=len(ps)+j+1
            require(1<=i<=j<=len(ps),'paragraph out of range')
            c=d.Text.createTextCursorByRange(ps[i-1].Start);c.gotoRange(ps[j-1].End,True);a=[c]
        elif choice in ['find','match']:
            s=str(args[1]);require(0<len(s)<160,'short nonempty literal required')
            q=d.createSearchDescriptor();q.SearchString=s;q.SearchCaseSensitive=True;q.SearchRegularExpression=False
            x=d.findAll(q);require(0<x.Count<=2000,'text not found or too many matches')
            for i in range(x.Count):
                span=x.getByIndex(i)
                if len(args)>2:
                    offset=integer(args[2],0,len(s)-1);length=integer(args[3],1,len(s)-offset)
                    cur=span.Text.createTextCursorByRange(span.Start);cur.goRight(offset,False);cur.goRight(length,True)
                    a.append(cur)
                else:a.append(span)
        elif choice=='italic':
            for p in self.paras():
                e=p.createEnumeration()
                while e.hasMoreElements():
                    obj=e.nextElement()
                    if getattr(getattr(obj,'CharPosture',None),'value',None)in ['ITALIC','OBLIQUE']:a.append(obj)
        elif choice=='highlight':
            for p in self.paras():
                e=p.createEnumeration()
                while e.hasMoreElements():
                    obj=e.nextElement()
                    if getattr(obj,'CharBackColor',-1)not in(-1,None)or getattr(obj,'CharHighlight',-1)not in(-1,None):a.append(obj)
        elif choice=='table':
            t=d.TextTables.getByIndex(integer(args[1],1,d.TextTables.Count)-1)
            for name in t.CellNames:
                x=t.getCellByName(name);c=x.createTextCursor();c.gotoStart(False);c.gotoEnd(True)
                if c.String:a.append(c)
        else:raise BadAction('unknown text selector')
        require(0<len(a)<=5000,'empty or oversized selection');self.targets=a;self.selection=args
        try:self.v.select(a[0])
        except Exception:pass
        return f'{len(a)} text selections'
    def writer(self,op,*args):
        d=self.d
        if op=='select':return self.selecttext(args)
        if op=='page_numbers':
            page=d.StyleFamilies.getByName('PageStyles').getByName(self.v.ViewCursor.PageStyleName)
            page.FooterIsOn=True
            footer=page.FooterText
            c=footer.createTextCursor();c.gotoEnd(False)
            c.ParaAdjust={'left':0,'right':1,'center':3}[str(args[0])]
            field=d.createInstance('com.sun.star.text.TextField.PageNumber')
            field.NumberingType=4;field.SubType=uno.Enum('com.sun.star.text.PageNumberType','CURRENT')
            footer.insertTextContent(c,field,False);return 'field inserted'
        if op=='append':
            s=str(args[0]);require(0<len(s)<3000,'invalid length')
            c=d.Text.createTextCursor();c.gotoEnd(False);d.Text.insertString(c,'\r'+s,False);return 'appended'
        if op=='page_break':
            c=d.Text.createTextCursor();c.gotoEnd(False)
            d.Text.insertControlCharacter(c,0,False);c.BreakType=uno.Enum('com.sun.star.style.BreakType','PAGE_BEFORE');return 'inserted'
        require(self.targets,'select text first')
        if op=='to_table':
            require(len(self.targets)==1,'one selection required');c=self.targets[0];sep=str(args[0]);require(len(sep)==1,'separator length 1')
            rows=[[v.strip()for v in line.split(sep)]for line in c.String.splitlines()if line.strip()]
            nr=len(rows);nc=max(map(len,rows));require(0<nr*nc<3000,'size limit')
            t=d.createInstance('com.sun.star.text.TextTable');t.initialize(nr,nc)
            d.Text.insertTextContent(c,t,True)
            for i,row in enumerate(rows):
                for j,v in enumerate(row):t.getCellByPosition(j,i).String=v
            self.targets=[];self.selection='none';return 'table created'
        for c in self.targets:
            if op=='align':c.ParaAdjust={'center':3,'left':0,'right':1,'justify':2}[args[0]]
            elif op=='spacing':
                s=LineSpacing();s.Mode=0;s.Height=integer(round(100*float(args[0])),50,500);c.ParaLineSpacing=s
            elif op=='font':
                n=str(args[0]);require(0<len(n)<=64,'font name')
                c.CharFontName=n;c.CharFontNameAsian=n;c.CharFontNameComplex=n
            elif op=='size':c.CharHeight=float(integer(args[0],3,144))
            elif op=='color':c.CharColor=int(str(args[0]).lstrip('#'),16)
            elif op=='subscript':c.CharEscapement=-33;c.CharEscapementHeight=58
            elif op=='superscript':c.CharEscapement=33;c.CharEscapementHeight=58
            elif op=='strike':c.CharStrikeout=1
            elif op=='bold':c.CharWeight=150.0
            elif op=='underline':c.CharUnderline=1
            elif op=='unhighlight':
                c.CharBackColor=-1
                if c.PropertySetInfo.hasPropertyByName('CharHighlight'):c.CharHighlight=-1
            elif op=='case':
                mode={'upper':'UpperCase','title':'TitleCase','lower':'LowerCase','sentence':'SentenceCase'}[args[0]]
                self.v.select(c)
                br.sm.createInstanceWithContext('com.sun.star.frame.DispatchHelper',br.ctx).executeDispatch(self.v.Frame,'.uno:ChangeCaseTo'+mode,'',0,())
            elif op=='replace':
                a,b=str(args[0]),str(args[1]);require(a and len(a)<140 and len(b)<300,'literal length')
                s=c.String;require(a in s,'text not found');require(len(s.replace(a,b))<160000,'result too long')
                c.String=s.replace(a,b).replace('\n','\r')
            else:raise BadAction('unknown writer operation '+str(op))
        return 'ok'
    def area(self,s):
        s=str(s).replace('$','')
        if '!'in s:
            name,s=s.rsplit('!',1);sheet=self.d.Sheets.getByName(name.strip("'"))
        else:sheet=self.active
        require(re.fullmatch('[A-Za-z]{1,3}[1-9][0-9]{0,5}(:[A-Za-z]{1,3}[1-9][0-9]{0,5})?',s),'A1 notation required')
        area=sheet.getCellRangeByName(s.upper());q=area.RangeAddress
        require((1+q.EndRow-q.StartRow)*(1+q.EndColumn-q.StartColumn)<=50000,'range too large')
        return area
    def calc(self,op,*args):
        d=self.d;sh=self.active
        if op in ('sheet','new_sheet','duplicate'):
            name=str(args[0]);require(0<len(name)<32 and not re.search(r'[:*\\/\[\]?]',name),'sheet name')
            if op=='new_sheet':d.Sheets.insertNewByName(name,d.Sheets.Count)
            if op=='duplicate':d.Sheets.copyByName(sh.Name,name,integer(args[1],0,d.Sheets.Count)if len(args)>1 else d.Sheets.Count)
            self.active=d.Sheets.getByName(name);self.v.setActiveSheet(self.active)
            self.selection='none';self.targets=[];return 'active sheet '+name
        if op=='rename':
            n=str(args[0]);require(0<len(n)<32,'sheet name');sh.Name=n;return 'renamed'
        if op=='freeze':self.v.freezeAtPosition(integer(args[0],0,1024),integer(args[1],0,100000));return 'frozen'
        if op=='zoom':self.v.ZoomValue=integer(args[0],20,400);return 'zoom changed'
        if op=='select':
            area=self.area(args[0]);self.v.select(area);self.targets=[area];self.selection=args
            return 'range selected'
        if op=='set':
            area=self.area(args[0]);q=area.RangeAddress;value=args[1]
            require(q.StartRow==q.EndRow and q.StartColumn==q.EndColumn,'single cell required')
            c=area.getCellByPosition(0,0)
            if isinstance(value,(float,int)):c.Value=float(value)
            elif str(value).startswith('='):c.Formula=formula(str(value))
            else:
                require(len(str(value))<=2000,'string too long');c.String=str(value)
            self.v.select(area)
            if c.Error:raise BadAction('formula error '+str(c.Error))
            return 'updated '+str(args[0])
        if op in ('copy','transpose'):
            a=self.area(args[0]);t=self.area(args[1]);q=a.RangeAddress
            dest=t.getCellByPosition(0,0).CellAddress
            if op=='copy':t.Spreadsheet.copyRange(dest,q)
            else:
                values=tuple(zip(*a.DataArray))
                t.Spreadsheet.getCellRangeByPosition(dest.Column,dest.Row,dest.Column+len(values[0])-1,dest.Row+len(values)-1).DataArray=values
            return 'copied'
        if op=='reorder':
            a=self.area(args[0]);aa=a.DataArray;idx=[integer(i,1,len(aa[0]))-1 for i in args[1]]
            require(sorted(idx)==list(range(len(aa[0]))),'permutation required')
            a.DataArray=tuple(tuple(row[i]for i in idx)for row in aa);return 'updated'
        require(self.targets,'select range first')
        a=self.targets[0];q=a.RangeAddress
        if op=='merge':a.merge(True)
        elif op=='unmerge':a.merge(False)
        elif op=='fill_down':
            a.fillAuto(uno.Enum('com.sun.star.sheet.FillDirection','TO_BOTTOM'),1)
        elif op=='fill_right':
            a.fillAuto(uno.Enum('com.sun.star.sheet.FillDirection','TO_RIGHT'),1)
        elif op=='fill_blanks':
            v=[list(x)for x in a.DataArray]
            for i in range(1,len(v)):
                for j in range(len(v[i])):
                    if v[i][j]=='':v[i][j]=v[i-1][j]
            a.DataArray=tuple(map(tuple,v))
        elif op=='sort':
            idx=integer(args[0],1,q.EndColumn-q.StartColumn+1)-1
            asc=args[1]in ('asc','ascending',True)
            vals=list(a.DataArray);k=1 if len(args)>2 and args[2]else 0
            vals[k:]=sorted(vals[k:],key=lambda r:r[idx],reverse=not asc);a.DataArray=tuple(vals)
        elif op=='format':
            fmt=str(args[0]);require(0<len(fmt)<70,'invalid format')
            loc=uno.createUnoStruct('com.sun.star.lang.Locale');loc.Language='en';loc.Country='US'
            key=d.NumberFormats.queryKey(fmt,loc,True)
            if key==-1:key=d.NumberFormats.addNew(fmt,loc)
            a.NumberFormat=key
        elif op=='background':a.CellBackColor=int(str(args[0]).lstrip('#'),16)
        else:raise BadAction('unknown sheet operation '+str(op))
        return 'ok'
    def apply(self,a):
        require(type(a)==list and len(a)>0 and type(a[0])==str,'list of commands required')
        if a[0]=='save':
            require(self.count>0,'edit the file before saving')
            self.d.store();self.saved=True
            return 'saved'
        if a[0]=='stop':raise BadAction('no supported tool')
        if self.kind=='Writer':status=self.writer(*a)
        else:status=self.calc(*a)
        if a[0]not in ['select','sheet']:self.count+=1
        return status
