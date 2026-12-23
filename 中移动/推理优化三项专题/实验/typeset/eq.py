"""Build editable Office Math objects with labeled fractions and subscripts."""
from copy import deepcopy
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
def add(parent,kind):
    v=OxmlElement('m:'+kind);parent.append(v);return v
def build(template,formula):
    para=deepcopy(template)
    parent=para.xpath('.//m:oMath')[0];style=parent.xpath('.//m:r')[0] if False else next(parent.iter(qn('m:r')))
    for x in list(parent):parent.remove(x)
    def typeset(root,s):
        def run(t):
            if not t:return
            el=deepcopy(style);next(el.iter(qn('m:t'))).text=t
            root.append(el)
        a=b=0
        while a<len(s):
            if s[a]!='{':a+=1;continue
            run(s[b:a])
            depth=0;portions=[];start=a+1
            for j in range(a+1,len(s)):
                if s[j]=='{':depth+=1
                elif s[j]=='}':
                    if depth==0:
                        portions.append(s[start:j]);break
                    depth-=1
                elif s[j]=='|' and not depth:
                    portions.append(s[start:j]);start=j+1
            else:raise ValueError(s)
            typ,x,y=portions
            name,p,q={'f':('f','num','den'),'sub':('sSub','e','sub'),'sup':('sSup','e','sup')}[typ]
            el=add(root,name)
            typeset(add(el,p),x);typeset(add(el,q),y)
            a=b=j+1
        run(s[b:])
    typeset(parent,formula)
    return para
