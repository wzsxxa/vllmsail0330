from report import *
import importlib,sys,os
for i in range(1,12):
    if Path('s%02d.py'%i).exists():
        getattr(importlib.import_module('s%02d'%i),'section'+str(i))()
selection=[int(k) for k in sys.argv[1:]] or list(pages)
fits=json.loads(Path('fit.json').read_text()) if Path('fit.json').exists() else {}
render(selection,os.getenv('OUT','chapter'),fits)
if len(selection)==72 and os.getenv('OUT','chapter')=='chapter':
    from manuscript import manuscript
    manuscript()
