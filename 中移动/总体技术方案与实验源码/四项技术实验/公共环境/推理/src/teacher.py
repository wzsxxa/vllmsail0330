"""Collect disjoint teacher outputs for a small block proposer. No test examples or labels."""
from pathlib import Path
import time,json,random,sys,concurrent.futures,collections
import measure as m
def question(i):
    rng=random.Random(73030+i)
    tasks=['归纳以下巡检数据，分析告警来源和排查过程。','给出下面日志的 Python 读取、清洗、统计脚本及单元测试。','按如下数据生成 JSON 工单流，包含 id、机房、数据量、异常 字段，给出 25 条。','逐字复制并排版以下巡检记录，保留全部内容。','分析以下业务记录，计算各组平均占比，逐步解释怎么算。','Write a short diagnostic note in English on the following network events.','写一个 Python 函数，实现累加、移动平均与阈值告警。','按机房和故障类型统计，请给出逐条中文说明。']
    text=f'任务单 {i+20000}，'+tasks[i%len(tasks)]
    for j in range(rng.randrange(4,18)):
        room=rng.choice(['东','南','西','北','中心','华东','华南'])
        text+='\n工单%d %s区 上行%dGB 连接失败%d次'%(i+j,room,rng.randrange(20,155),rng.randrange(1,20))
    return text
def generate(i):
    p=m.chatid(question(i))
    ans=m.post('/v1/completions',dict(prompt=p,temperature=0,return_token_ids=True,max_tokens=320)).json()['choices'][0]
    return dict(i=i,context=p,ids=ans['token_ids'],stop=ans['finish_reason'])
if __name__=='__main__':
    m.boot(sys.argv[1]);p=Path('raw/train');p.mkdir(exist_ok=True);f=p/'teacher.jsonl'
    present={r['i']for r in map(json.loads,f.read_text().splitlines())}if f.exists()else set()
    with f.open('a',buffering=1)as g,concurrent.futures.ThreadPoolExecutor(16)as pool:
        for v in pool.map(generate,[i for i in range(1024)if i not in present]):
            print(json.dumps(v,separators=(',',':')),file=g)
            if v['i']%64==63:print(v['i']+1,flush=True)
