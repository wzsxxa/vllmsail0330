"""Warm the common model with a blank office screen. No task is opened or scored."""
import sys,json,hashlib,requests
import scopeedit as q
from pathlib import Path
port=int(sys.argv[1]);widths=[int(i)for i in sys.argv[2:]]
f=q.guard.f;h=q.guard.h
h.connect()
q.guard.e.plain=False
session=requests.Session();session.trust_env=False
warm=[]
for idx,w in enumerate(widths):
    session.trace_id='idle-screen-'+str(idx)
    f.profile='reference' if w==1440 else 'grammar'
    model,take=f.original[:2] if w==1440 else (f.invoke,f.compressed)
    b64,meta,_=take(w,Path.home())
    ans=model(port,session,'Writer',1 if w==1440 else 6,'No file is open. Return only [["stop"]].','{}',[],b64)
    warm.append(dict(width=w,elapsed=ans['model_s'],inp=ans['usage']['prompt_tokens'],out=ans['usage']['completion_tokens']))
print(json.dumps(warm))
