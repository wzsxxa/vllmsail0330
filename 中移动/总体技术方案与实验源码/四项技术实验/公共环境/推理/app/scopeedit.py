"""Restrict only ambiguous object edits, and keep a format setting bound to a selection.
All arms share the original calendar, action budget, editor primitives and file scorer.
Only document state and the individual tool call are visible in the decision functions.
"""
import flexible as guard
from flexible import Checked,Observed,Presentation,BadAction
from actions import require
class Versioned(Checked):
    scoped={'font','size','spacing','color','align'}
    def __init__(self,doc):
        super().__init__(doc)
        self.written={}
        self.refresh=False
    def apply(self,cmd):
        op=cmd[0] if isinstance(cmd,list) and cmd and type(cmd[0])==str else None
        if self.kind=='Writer' and self.selection!='none':
            if op in self.scoped and len(cmd)==2 and op in self.written and self.written[op]!=cmd[1]:
                self.refresh=True
                return 'protected prior setting: select the intended target again before replacing '+op
            if self.refresh and op=='save':
                raise BadAction('select the intended target after a conflicting format change')
        result=super().apply(cmd)
        if self.kind=='Writer':
            if op=='select':
                self.written.clear();self.refresh=False
            elif self.selection!='none' and op in self.scoped and len(cmd)==2:
                self.written[op]=cmd[1]
        return result
class ByRole(Observed):
    roles=('title','all','text','image','body')
    # Non-destructive operations with explicit slide and semantic target only.
    direct=('font','size','bold','italic','color','align','fill','rotate','center','fit','stretch','move','scale')
    def apply(self,op):
        if isinstance(op,list) and len(op)>2 and type(op[1])==int and op[0] in self.direct and op[2] in self.roles and self.v.CurrentPage.Number!=op[1]:
            page=self.get(op[1])[0]
            require(len(self.targets(page,op[2]))>0,'no objects matching the requested role')
            return 'role resolved: '+Presentation.apply(self,op)
        return super().apply(op)
def make(doc):
    if doc.supportsService('com.sun.star.presentation.PresentationDocument'):return ByRole(doc)
    return Versioned(doc)
original=guard.make
def live(tag,*a,**kw):
    guard.make=make if tag.endswith(('_ui','_joint'))else original
    try:return guard.live(tag,*a,**kw)
    finally:guard.make=original
guard.h.live=live
if __name__=='__main__':guard.e.v.main()
