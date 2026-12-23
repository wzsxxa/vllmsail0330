"""Independent checks with the same output limit, cache separation, input resolution and model.
Change neither the real tool effects nor the scorer. Leave caller identity outside the prompt.
"""
import visual as v
import re,requests,json,sys
from pathlib import Path
f=v.f;h=f.h
request=requests.Session.post
def send(session,url,*a,**k):
    assert url.startswith('http://127.0.0.1:')
    body=k['json'];body['max_tokens']=384
    body['cache_salt']=h.digest(session.trace_id.encode())
    system=body['messages'][0]
    if f.profile=='reference':
        system['content']=re.sub(r'^Session [0-9]+\n','',system['content'])
    if plain:body.pop('structured_outputs',None)
    return request(session,url,*a,**k)
requests.Session.post=send
origin=h.live
def choose(tag,*a,**k):
    global plain
    plain=tag.endswith('free')
    return origin(tag,*a,**k)
h.live=choose
if __name__=='__main__':v.main()
