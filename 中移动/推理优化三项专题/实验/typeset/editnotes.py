"""Evidence for the four-arm desktop check. Match the independent post-run reads by receipt and step."""
from sheets import *
from trial20 import visits, domain, countfull


def action_records(letters='AB'):
    checks, actions = [], []
    causes = {'none':'无', 'page':'跨页确认', 'initial':'首次放弃'}
    feedback = {'role':'直接定位', 'conflict':'选区冲突', 'view':'需要查看', '':'—'}
    for letter in letters:
        key = 'scope'+letter
        role = rows('desktop', key+'.edits')
        assert len(role) == 20
        for arm in ('raw','ui','limit','joint'):
            name = key+'_'+arm
            perf = {v['id']:v for v in visits(name)}
            rules = {v['id']:v for v in rows('desktop',name+'.rules')}
            assert len(perf) == 91 and perf.keys() == rules.keys()
            for uid, r in rules.items():
                u = perf[uid]
                assert r['receipt'] == u['receipt'] and r['score'] == u['score']
                i = 5+len(checks)
                checks.append([name,domain[u['domain']],txt(uid[:8]),r['matched'],r['conflicts'],r['foreign'],causes[r['reason']],
                     r['score'],u['rounds'],u['nops'],dec(u['init_s'],4),dec(u['total_s'],4),dec(u['judge_sec'],4),
                     expr(f'SUM(K{i}:M{i})',countfull([u],3),'f4'),txt(u['receipt'][:20]),txt(uid)])
            for v in [r for r in role if r['run'] == name]:
                u=perf[v['task']]
                r=rules[v['task']]
                assert u['receipt']==v['receipt'] and u['score']==v['score']
                flatsteps=[(i+1,op)for i,s in enumerate(u['steps'])for op in s['ops']]
                assert sum(a['reason']=='role'for a in v['steps'])==r['matched']
                assert sum(a['reason']=='conflict'for a in v['steps'])==r['conflicts']
                for j,((step,op),a)in enumerate(zip(flatsteps,v['steps'],strict=True)):
                    assert a['turn']==step and a['err']==op['err'] and a['tool']==op['tool']
                    actions.append([name,domain[u['domain']],txt(v['task'][:8]),j+1,step,a['tool'],a['page']or'—',a['target']or'—',
                                    int(a['err']),feedback[a['reason']],u['score'],txt(u['receipt'][:20])])
    return checks,actions


def extra20(book):
    if "finish20"in book.specification["tables"]:ending_view(book)
    checks,actions=action_records()
    book.data('对象检查','同一份文件在四种执行设置下的交互检查',
        '直接定位、选区冲突和跨页拦截均按动作计数。回退按任务统计。用时按秒计。每行是一份原件在指定轮次和执行方式下的独立记录。',
        '服务与方式|应用|题号前缀|直接定位|选区冲突|跨页拦截|回退|得分|调用|动作|准备|执行|评分|全程|执行记录摘要|任务编号',checks,
        '22 14 14 12 12 12 15 10 10 10 13 13 13 13 26 43','desktop/scope*.rules.jsonl · visits/scope*.jsonl',None,3,'scoperule20 scopegain20')
    book.data('跨页与选区','标题移动、文本样式、多项修改与行距调整的逐次动作',
        '只保留页号、角色、序号和段落等定位信息。调用编号表示一次模型请求，操作编号在整项任务内连续计数。任务得分对应最后一次独立文件判分。',
        '服务与方式|应用|题号前缀|操作编号|调用编号|工具|页号|对象或段落|报错|检查结果|任务得分|执行记录摘要',actions,
        '22 13 14 12 12 19 10 23 10 15 13 26','desktop/scope*.edits.jsonl · app/edit_review.py',None,3,'role20')
    entries=[]
    for z in jo(RAW/'desktop/command_replay.json'):
        effects={'Checked':'同选区继续','Versioned':'检查选区','Observed':'逐页确认','ByRole':'按对象确认'}
        line=z.get('spacing',['—']*3)
        note=next(({'conflict':'拦下冲突','page':'先看目标页','role':'直接定位'}[k] for k in z['statuses']if k in ('conflict','page','role')),'正常')
        entries.append([['行距甲','行距乙','行距丙','移动标题','调整字体','文字设色'][z['ix']],z['origin'],txt(z['id'][:8]),effects[z['mode']],len(z['commands']),sum(map(len,z['commands'])),len(z['statuses']),note,z['saved'],*line,int(z['file_score']),txt(z['trace_receipt'][:20]),txt(z['inhash'][:20]),txt(z['outhash'][:20])])
    book.data('固定操作复验','同一组指令在两份原件副本上的独立检查',
        '每两行对应同一组指令的两套执行规则。最后三列列出原操作记录、初始文件和复验结果的摘要前缀。任一任务都没有重复计分，未写回的演示文稿以原件副本评分。',
        '指令组|记录来源|题号前缀|执行规则|回答数|原动作数|已尝试|反馈|已保存|首段行距|二段行距|三段行距|得分|操作摘要|输入摘要|输出摘要',entries,
        '14 20 14 15 11 12 11 14 11 13 13 13 10 25 25 25','desktop/command_replay.json · app/command_cases.py · app/command_score.py',None,3,'isolate20')
    fill=[]
    for r in jo(RAW/'desktop'/'fill_check.json'):
        match,=[v for v in visits(r['run'])if v['id']==r['id']]
        assert r['receipt']==match['receipt'] and r['rounds']==match['rounds'] and r['file_score']==match['score']
        assert r['sequence']==[op['tool']for step in match['steps']for op in step['ops']]
        source,=[v for v in rows('desktop',r['run']+'.score') if v['id']==r['id']]
        assert source['sha256']==r['out']
        fill.append([r['run'],txt(r['id'][:8]),r['rounds'],' → '.join({'fill_down':'向下填充','set':'写入','select':'选择','save':'保存'}[k]for k in r['sequence']),r['area'],
           r['formula_count'],r['nonempty'],r['errors'],r['file_score'],txt(r['receipt'][:20]),txt(r['out'][:20])])
    assert len(fill)==8
    book.data('填充顺序','写入、填充先后次序与保存文件中的实际公式数',
        '由独立程序打开两轮四种方式生成的工作表，分别读取公式和计算结果。错误计数只反映指定范围内的公式错误，不包含漏填。',
        '执行编号|题号前缀|调用次数|动作顺序|复核范围|公式数|非空数|错误数|文件分|记录摘要|输出摘要',fill,
        '21 14 12 49 12 11 11 11 10 25 25','desktop/fill_check.json · app/read_fill.py',None,2,'scopegain20')
    if (RAW/'desktop'/'transfer_arguments.json').exists():
        cells=[]
        for reg in jo(RAW/'desktop/transfer_arguments.json'):
            v,=[z for z in visits(reg['run']) if z['id']==reg['id']]
            assert all(reg[k]==v[k] for k in ('receipt','score','inhash','outhash','rounds'))
            ops=[(i,o['tool'],bool(o['err']))for i,s in enumerate(v['steps'],1)for o in s['ops']]
            assert ops==[(i,name,err)for i,name,args,err in reg['actions']]
            fmtv=reg.get('saved_style')
            stats=[fmtv['styles'],fmtv['yellow_rgb'],fmtv['yellow_face']] if fmtv else ['—']*3
            for j,(i,name,args,err)in enumerate(reg['actions'],1):
                cells.append([txt(v['id'][:8]),'主模型'if v['run'].startswith('scope')else'较小模型',v['run'],
                    i,j,name,txt(' / '.join(map(str,args))or '—'),int(err),v['score'],*stats,txt(v['receipt'][:18]),txt(v['outhash'][:18])])
        book.data('操作参数','相同任务在两套权重、两轮执行中的目标区域与格式参数',
            '两项取自较小模型首轮原版通过而优化后未通过的任务。动作号按每次尝试累计。第 5 页文字的颜色、黄色和字体列分别统计显式 RGB、黄色 RGB、字体名为 yellow 的文字段数。每个动作行重复同一份文件的结果。',
            '任务编号|模型|执行编号|调用|动作号|工具|目标与参数|报错|任务得分|颜色|黄色|字体|执行记录摘要|结果文件摘要',cells,
            '14 13 20 10 10 15 32 10 12 10 10 10 24 24','desktop/transfer_arguments.json · app/casefields.py',None,3,'transfermodel20')
    rfile=RAW/'desktop'/'second_read.json'
    if rfile.is_file():
        independent=jo(rfile)
        checks=[]
        for z in independent['measurements']:
            name=z['name'];raw=RAW/'desktop'/(name+'.score.jsonl')
            assert z['original_scores']==hashlib.sha256(raw.read_bytes()).hexdigest()
            assert z['passed']==sumf(list(map(json.loads,raw.read_bytes().splitlines())),'score')
            pos=len(checks)+5
            checks.append([name,'初始文件' if name in ('unopened','untouched')else '实测结果',z['n'],int(z['passed']),int(z['files_passed']),
                expr(f'E{pos}-D{pos}',len(z['file_only']),'int'),z['early_stops'],z['initial_not_scored'],txt('、'.join(a[:8]for a in z['file_only'])or '—'),
                txt(z['original_scores'][:20]),txt(z['results'][:20])])
        book.data('独立重评','重新打开原件和执行结果后的两种判定',
            '任务分沿用明确放弃记 0 的规则。文件分只检查文档本身。初次未评指执行端明确放弃后，较早的判分程序未再独立检查文件的次数。两套程序都检查过的分项分数已逐一核对。',
            '执行编号|文件类型|份数|任务分|文件分|多计数|明确放弃|初次未评|差异题号前缀|初评表摘要|复验结果摘要',checks,
            '24 15 10 11 11 11 13 14 24 25 25','desktop/second_read.json · app/rescore.py',None,2,'equal20 all91')
def ending_view(book):
    from finalrules import score3,author_groups,zoomtest
    pairs=list(author_groups())
    common=set.intersection(*({a['id']for a,b in v if a['score']and b['score']and a['run'].split('_')[0][-1]==l}for name,v in pairs for l in 'AB'))
    both=[];shared=[]
    for name,v in pairs:
        for a,b in v:
            i=len(both)+5
            r,s=score3(a),score3(b)
            label=a['run'].split('_')[0][-1]
            origin=[name,label,domain[a['domain']],txt(a['id'][:8])]
            both.append([*origin,a['status'],b['status'],*[x for y in zip(r,s)for x in y],
                 *[expr(f'{c}{i}*{d}{i}',r[j]*s[j],'int')for j,(c,d)in enumerate([('G','H'),('I','J'),('K','L')])],
                 dec(countfull([a],3),6),dec(countfull([b],3),6),int(a['id']in common)])
            if a['id']in common:
                for method,row in [('逐次执行',a),('按对象确认',b)]:
                    pos=len(shared)+5
                    shared.append([*origin,method,row['rounds'],row['nops'],
                         *[dec(row[key],6)for key in ('init_s','model_s','total_s','judge_sec')],
                         expr(f'H{pos}+J{pos}+K{pos}',countfull([row],3),'f5'),txt(row['inhash'][:18]),txt(row['receipt'][:18])])
    assert len(both)==364 and len(shared)==len(common)*8==112
    book.data('交付判定','两轮逐项核对文件得分、执行状态和主动保存',
         '原方式为逐次执行，新方式按对象确认。共同列按两边分数相乘。全程用时以秒计。最后一列的 1 表示该题两套模型、两轮、两种方式共八次全部取得任务分。',
         '模型|轮次|应用|题号|原状态|新状态|原文件|新文件|原任务|新任务|原主动|新主动|共同文件|共同任务|共同主动|原全程|新全程|八次均通过',both,
         '14 10 13 14 16 16 11 11 11 11 11 11 13 13 13 15 15 16','visits · scope 和 check · raw 与 joint',None,4,'finish20 transfermodel20')
    book.data('相同文件','同一任务在两套模型上共完成八次时的文件内容和计时',
         '时间以秒计，模型耗时已经包含在执行时间中，全程只加准备、执行和评分。按任务编号对齐原件摘要。每种模型在这些文件上各有 28 组配对。',
         '模型|轮次|应用|题号|处理方式|请求|动作|准备|模型耗时|执行|评分|全程|输入摘要|执行记录摘要',shared,
         '14 10 13 14 16 10 10 15 15 15 15 15 24 24','visits · scope 和 check · 两轮、两类模型',None,4,'subset20 sametime20')
    z=[]
    for q in zoomtest():
        zooms=' → '.join(str(v)for op,v,e in q['actions']if op=='zoom')
        z.append([q['run'],txt(q['id'][:8]),q['status'],q['initial'],zooms,q['final'],int(q['file_score']),q['score'],int(q['status']=='saved'),txt(q['outhash'][:18]),txt(q['receipt'][:18])])
    book.data('缩放与保存','工作表设定的显示比例与最终文件的独立回读',
        '原件和结果以百分数值表示。缩放指令按模型生成的动作次序列出。主动一列只表示模型发出了有效保存指令。未主动保存的修改由程序在退出时写回。',
        '执行组|题号|状态|原件|缩放指令|结果|文件分|任务分|主动|输出摘要|执行记录摘要',z,
        '21 14 17 10 36 10 11 11 10 24 24','desktop/zoom_check.json · app/zoomcheck.py',None,3,'finish20')
