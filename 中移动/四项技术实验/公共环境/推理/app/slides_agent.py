"""Frozen cross-application transfer. General Impress editor for local files only.
Allows ordinary slide/shape operations. No input from expected files or benchmark metadata.
"""
from actions import BadAction,require,integer
from bridge import uno
from pathlib import Path
import json,math,re,sys
import visual as v
f=v.f;h=f.h
def color(s):
    x=str(s).removeprefix('#');require(bool(re.fullmatch('[0-9a-fA-F]{6}',x)),'six hex digits')
    return int(x,16)
def enum(typ,val):return uno.Enum('com.sun.star.'+typ,val)
def seq(obj):return [obj.getByIndex(i)for i in range(obj.Count)]
def text(s):return getattr(s,'String','')
def kind(s):
    z=s.ShapeType.split('.')[-1]
    if any(x in z for x in ['Graphic','Image']):return 'image'
    if 'Title' in z:return 'title'
    if 'Text' in z or text(s):return 'text'
    return z.replace('Shape','')
def bounded(x):
    x=float(x);require(math.isfinite(x)and -2500<=x<=2500,'invalid dimension')
    return round(x*100)
class Presentation:
    def __init__(self,doc):
        require(doc.supportsService('com.sun.star.presentation.PresentationDocument'),'presentation only')
        self.d=doc;self.kind='Impress';self.count=0;self.saved=False;self.v=doc.CurrentController
        self.pages=doc.DrawPages
    def brief(self):
        p=self.v.CurrentPage
        return dict(application=self.kind,slides=self.pages.Count,slide=p.Number,mm=[round(p.Width/100,2),round(p.Height/100,2)],objects=[
           [i,kind(a),text(a)[:35]]for i,a in enumerate(seq(p)[:16],1)])
    def get(self,q):
        if q=='all':return seq(self.pages)
        if q=='current':return [self.v.CurrentPage]
        if q=='master':return seq(self.d.MasterPages)
        if isinstance(q,list):return [self.get(x)[0]for x in q[:48]]
        return [self.pages.getByIndex(integer(q,1,self.pages.Count)-1)]
    def targets(self,s,q):
        if q=='all':return seq(s)
        if q in ('image','text','title','body','shape'):
            return [x for x in seq(s) if (q=='text'and text(x))or(kind(x)==q)or(q=='body'and kind(x)=='text')or(q=='shape'and kind(x)not in ('title','image'))]
        if isinstance(q,str) and not q.isdigit():return [x for x in seq(s) if q.lower()in text(x).lower()]
        return [s.getByIndex(integer(q,1,s.Count)-1)]
    def style(self,s,key,val):
        c=s.Text.createTextCursor();c.gotoStart(False);c.gotoEnd(True)
        if key=='font':c.CharFontName=str(val)[:64]
        elif key=='size':c.CharHeight=float(integer(val,1,400))
        elif key=='bold':c.CharWeight=150.0 if val else 100.0
        elif key=='italic':c.CharPosture=enum('awt.FontSlant','ITALIC'if val else'NONE')
        elif key=='color':c.CharColor=color(val)
        elif key=='align':c.ParaAdjust=integer({'left':0,'right':1,'center':3,'justify':2}[val],0,3)
        else:raise BadAction('unknown format')
    def change(self,op,sl,obj,z):
        if op=='remove':sl.remove(obj)
        elif op in ('font','size','color','bold','italic','align'):
            if not text(obj):return 0
            self.style(obj,op,z[0])
        elif op=='replace':
            old,new=map(str,z[:2]);require(0<len(old)<=256 and len(new)<=512,'invalid length')
            s=text(obj)
            if old not in s:return 0
            obj.String=s.replace(old,new)
        elif op=='fill':
            obj.FillStyle=enum('drawing.FillStyle','SOLID');obj.FillColor=color(z[0])
        elif op=='rotate':obj.RotateAngle=round(100*float(z[0]))%36000
        elif op=='move':
            a=obj.Position;a.X=bounded(z[0]);a.Y=bounded(z[1]);obj.Position=a
        elif op=='scale':
            a=obj.Size;a.Width=bounded(z[0]);a.Height=bounded(z[1]);obj.Size=a
        elif op in ('fit','stretch','center'):
            a=obj.Size
            if op=='stretch':a.Width=sl.Width;a.Height=sl.Height;obj.Size=a
            elif op=='fit':
                ratio=min(sl.Width/a.Width,sl.Height/a.Height)
                a.Width=round(a.Width*ratio);a.Height=round(a.Height*ratio);obj.Size=a
            top=obj.Position;top.X=(sl.Width-a.Width)//2;top.Y=(sl.Height-a.Height)//2;obj.Position=top
        else:raise BadAction('operation unavailable')
        return 1
    def apply(self,a):
        require(isinstance(a,list)and len(a)>0,'operation array required')
        op=a[0]
        if op=='save':
            require(self.count>0,'make an edit first');self.d.store();self.saved=True;return 'saved'
        if op=='stop':raise BadAction('cannot perform with available tools')
        if op=='show':self.v.CurrentPage=self.get(a[1])[0];return 'shown'
        done=0
        for page in self.get(a[1]):
            if op=='background':
                bg=self.d.createInstance('com.sun.star.drawing.Background')
                bg.FillStyle=enum('drawing.FillStyle','SOLID');bg.FillColor=color(a[2]);page.Background=bg;done+=1
            elif op=='orientation':
                require(a[2]in ('portrait','landscape'),'portrait or landscape')
                width,height=page.Width,page.Height
                if (a[2]=='portrait')!=(width<height):page.Width=height;page.Height=width
                done+=1
            elif op=='hide':page.Visible=not bool(a[2]);done+=1
            elif op=='delete':
                require(self.pages.Count>1 and a[1]not in ('all','master'),'at least one slide')
                self.pages.remove(page);done+=1
            elif op=='duplicate':self.d.duplicate(page);done+=1
            elif op=='numbers':page.IsPageNumberVisible=bool(a[2]);done+=1
            elif op=='textbox':
                require(len(a)==7 and len(str(a[2]))<=1000,'provide text and four coordinates')
                ob=self.d.createInstance('com.sun.star.drawing.TextShape');page.add(ob)
                self.change('move',page,ob,a[3:5]);self.change('scale',page,ob,a[5:]);ob.String=str(a[2]);done+=1
            else:
                require(len(a)>=3,'specify target')
                for item in self.targets(page,a[2]):done+=self.change(op,page,item,a[3:])
        require(done>0,'no matching objects')
        self.count+=1
        return 'changed '+str(done)
schema="""In Impress, S is slide number starting at 1, or "all", "current" or "master". T is a shape number starting at 1, the target group "image", "title", "body", "text" (all text including titles), "all", or a case-insensitive substring of its text. RRGGBB is six hex digits. Tools:
["show",S], ["hide",S,boolean], ["duplicate",S], ["delete",S], ["background",S,"RRGGBB"], ["orientation",S,"landscape"|"portrait"], ["numbers",S,boolean] show slide numbers.
["font",S,T,font_name], ["size",S,T,points], ["bold",S,T,boolean], ["italic",S,T,boolean], ["color",S,T,"RRGGBB"], ["align",S,T,"left"|"right"|"center"|"justify"], ["replace",S,T,old,new].
["fill",S,T,"RRGGBB"], ["remove",S,T], ["rotate",S,T,angle_degrees_counterclockwise], ["center",S,T], ["fit",S,T] fits and centers without distortion, ["stretch",S,T] fills slide, ["move",S,T,x_mm,y_mm], ["scale",S,T,width_mm,height_mm], ["textbox",S,text,x_mm,y_mm,width_mm,height_mm].
"""
if __name__=='__main__':
    h.Editor=Presentation;h.tools['Impress']=schema;f.schema['Impress']=schema
    v.main()
