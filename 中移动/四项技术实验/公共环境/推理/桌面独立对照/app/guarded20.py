"""Control restoration frequency and require a confirmed existing target.
Only the current tool receipt and whether a permit has been spent affect the restriction.
"""
CONFIRMED=frozenset(('show','set','font','size','bold','italic','underline','strike','color','align',
                    'spacing','background','rotate','center','fit','stretch','scale','move','zoom',
                    'fill','fill_down','fill_right','superscript','subscript','unhighlight','case'))

import scopeedit as c
from flexible import (clock,home,connect,capture,window,digest,load,requests,time,raw_live,
                   ImageChops,collections,shutil,json,decode,BadAction,f,h,e)

def live(tag,uid,port,cap,width,retain=False):
    e.plain=False
    if f.profile=='reference':
        return raw_live(tag,uid,port,cap,width,retain)
    manual=False; can_group=False; adaptive=tag.endswith(("_safe","_focus"))
    limited=tag.endswith('_safe')
    spent=False
    setup=clock()
    folder=home/'source'/uid
    spec=json.loads((folder/'task.json').read_text())
    dst=home/'out'/tag/uid;dst.mkdir(parents=True,exist_ok=True)
    if (dst/'done.json').exists():return
    src=folder/spec['name'];file=dst/src.name
    assert file.parent==dst
    shutil.copyfile(src,file)
    doc=load(file)
    try:
        title=window()
        for _ in range(10):
            if src.stem in title:break
            time.sleep(.1);title=window()
        if src.stem not in title:raise RuntimeError('unexpected window '+title[:92])
        editor=c.make(doc);prior=[];reps=collections.Counter();trace=[];status='budget';frames=[]
        limit=12;cap=min(6,max(1,cap));agent=requests.Session();agent.trust_env=False
        agent.trace_id=str(int(digest((uid+'_'+tag).encode())[:12],16)%900000000+100000000)
        # Ensure a stable initial desktop in both conditions before starting the wall clock.
        last=None
        for _ in range(10):
            thumbnail=capture(480)
            if last is not None and ImageChops.difference(thumbnail,last).getbbox()is None:break
            last=thumbnail;time.sleep(.07)
        init=clock()-setup;ts=time.time()
        start=clock()
        for i in range(12):
            if len(prior)>=limit:break
            if (clock()-start)>150:status='time_limit';break
            tick=clock()
            if manual:
                f.profile='reference'
                model,take,_=f.original
                use,ww=(cap if can_group else 1),1440
                # No previous file action when the very first decision said unsupported.
                hist=prior[1:] if prior and prior[0][0]==['stop'] else prior
            else:
                model,take=f.invoke,f.compressed
                use,ww,hist=cap,width,prior
            st=h.state(editor)
            b64,meta,screen=take(ww,dst)
            frames.append(screen)
            if src.stem not in window():status='focus';break
            answer=model(port,agent,editor.kind,min(use,limit-len(prior)),spec['instruction'],st,hist,b64)
            row=dict(i=i,one_by_one=manual,permitted=min(use,limit-len(prior)),observed_width=ww,restored=can_group,**meta,**answer,state=st,actions=[])
            trace.append(row);t=clock()
            if limited and can_group:spent=True
            can_group=False
            try:ops=decode(answer['response'],min(use,limit-len(prior)))
            except (ValueError,TypeError):
                ops=[];prior.append([['invalid'],'invalid JSON, supply only the list']);row['invalid']=True
            for op in ops:
                a=clock();err=None
                try:
                    result=editor.apply(op)
                except Exception as failure:
                    result='error: '+str(failure)[:100];err=type(failure).__name__
                prior.append([op,result])
                row['actions'].append(dict(cmd=op,elapsed=clock()-a,result=result,error=err))
                key=json.dumps([op,result],ensure_ascii=False);reps[key]+=1
                if editor.saved:status='saved';break
                if op==['stop']:
                    if not manual and not editor.count and len(prior)==1:
                        manual=True
                        break
                    status='unsupported'
                    break
                if editor.kind=='Impress' and isinstance(op,list) and op and op[0]=='show' and not err:
                    if reps[key]>=3:status='repeated'
                    break
                if err and editor.kind=='Impress' and 'use show before' in result:manual=True
                if reps[key]>=3:status='repeated';break
                if err:break
            # A single fully observed success unlocks a bounded list on the following call.
            # A failed call or a rejected operation always resets the permit.
            if adaptive and manual and status=='budget' and row['one_by_one'] and row['actions']:
                can_group=not any(q['error'] or q['cmd']==['stop'] or
                                  q['result'].startswith('protected prior setting:') for q in row['actions'])
                if limited:
                    can_group=can_group and not spent and len(row['actions'])==1 and row['actions'][0]['cmd'][0] in CONFIRMED
            row['execute_s']=clock()-t;row['round_s']=clock()-tick
            if status!='budget':break
        if not editor.saved and editor.count:
            # OSWorld's ordinary in-place tasks include saving as postconfig.
            doc.store()
        elapsed=clock()-start
        # Keep the terminal screenshot for audit, outside the timed interval.
        end=capture()
        result=dict(trace_id=agent.trace_id,id=uid,domain=spec['domain'],run=tag,start=ts,used_one_by_one=any(r["one_by_one"]for r in trace),cap=cap,width=width,port=port,total_s=elapsed,init_s=init,
            status=status,edits=editor.count,rounds=len(trace),nops=sum(len(r['actions'])for r in trace),
            inhash=digest(src.read_bytes()),outhash=digest(file.read_bytes()),model_s=sum(x['model_s']for x in trace),
            img_s=sum(x['prep_s']for x in trace),exec_s=sum(x['execute_s']for x in trace),
            htoks=sum(x['usage']['prompt_tokens']for x in trace),otoks=sum(x['usage']['completion_tokens']for x in trace),
            trace=trace)
        if retain:
            for i,view in enumerate(frames):(dst/f'step{i}.png').write_bytes(view)
            end.save(dst/'last.png')
        (dst/'done.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
        print(tag,uid[:8],status,len(trace),round(elapsed,3),result['otoks'],flush=True)
    finally:
        doc.setModified(False);doc.close(True)

h.live=live
if __name__=='__main__':e.v.main()
