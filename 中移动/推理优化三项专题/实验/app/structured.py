"""Keep the same visual action interface and action descriptions as agent.py.
Only the screen encoding, action bundling, request scoping and constrained decoder vary.
"""
import fast as f, json
h=f.h
def constrained(port,session,app,cap,instr,st,hist,b64):
    q='Task: '+instr+'\nCurrent state: '+st+'\nActions and results so far: '+json.dumps(hist,ensure_ascii=False,separators=(',',':'))+'\nCurrent desktop:'
    msgs=[dict(role='system',content=h.system(app,cap)),dict(role='user',content=[dict(type='text',text=q),dict(type='image_url',image_url={'url':b64})])]
    opts=dict(model='lab',messages=msgs,temperature=0,max_tokens=384,stream=False,chat_template_kwargs=dict(enable_thinking=False),cache_salt=h.digest(session.trace_id.encode()),structured_outputs=dict(regex=f.grammar(app)))
    start=h.clock()
    r=session.post('http://127.0.0.1:%d/v1/chat/completions'%port,json=opts,timeout=150)
    if r.status_code!=200:raise RuntimeError(f'HTTP {r.status_code} {r.text[:130]}')
    y=r.json();ans=y['choices'][0]
    return dict(response=ans['message']['content']or'',model_s=h.clock()-start,finish=ans['finish_reason'],usage=y['usage'],profile=f.profile)
if __name__=='__main__':
    f.invoke=constrained
    f.main()
