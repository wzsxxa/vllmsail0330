"""Same output cap, same document tooling and cache isolation across three arms.
Only the actual current document, visible state and the user instruction enter the planner.
"""
import equal as e
from slides_agent import Presentation,schema
import sys
h=e.h;f=e.f
other=h.Editor
def editor(doc):
    if doc.supportsService('com.sun.star.presentation.PresentationDocument'):return Presentation(doc)
    return other(doc)
h.Editor=editor;h.tools['Impress']=schema;f.schema['Impress']=schema
if __name__=='__main__':e.v.main()
