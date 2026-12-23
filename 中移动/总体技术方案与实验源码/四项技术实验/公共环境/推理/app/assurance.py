"""Verify results in the live document on the same generic tool interface.
No scorer, answers, task identifiers or outside files are available here.
"""
import equal as e
from actions import BadAction,Editor
import json
h=e.h
profile='plain'
class Scoped(Editor):
    def apply(self,op):
        result=super().apply(op)
        # Distinguish successive formatting commands even when the target is a different paragraph.
        if self.selection!='none' and op[0]not in ('select','save','sheet','stop'):
            result+=' selection '+json.dumps(self.selection,separators=(',',':'))[:80]
        return result
class Checked(Scoped):
    def calc(self,op,*args):
        if op not in ('fill_down','fill_right')or not self.targets:return super().calc(op,*args)
        a=self.targets[0]
        q=a.RangeAddress
        if (op=='fill_down'and q.StartRow==q.EndRow)or(op=='fill_right'and q.StartColumn==q.EndColumn):
            raise BadAction('select the full destination range before filling')
        # Always restore the original content of the range if the new formula creates an error.
        old=a.FormulaArray
        result=super().calc(op,*args)
        from com.sun.star.sheet.FormulaResult import ERROR
        found=a.queryFormulaCells(ERROR).getRangeAddresses()
        if found:
            a.FormulaArray=old
            raise BadAction('fill rolled back: formula errors. Check relative and absolute ranges, lock fixed tables with $.')
        return result
origin=h.live
def live(tag,*args,**kw):
    h.Editor={'plain':Editor,'scoped':Scoped,'check':Checked}[tag.split('_')[-1]]
    return origin(tag,*args,**kw)
h.live=live
if __name__=='__main__':e.v.main()
