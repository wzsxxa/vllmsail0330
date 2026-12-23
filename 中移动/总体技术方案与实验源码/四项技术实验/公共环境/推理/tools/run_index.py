"""Tabulate service invocations and the batch files saved under each service using the standard library."""
from pathlib import Path
import json,csv,sys
base=Path(__file__).resolve().parents[1]/'raw'
headers=['记录目录','启动编号','卡数','物理卡','TP','PP','分段层数','权重目录','配置摘要','数据类型','KV Cache 类型参数','最大序列数','最大长度','单轮预算','预测方法参数','候选数','Worker 类参数','进入就绪','就绪时间（s）','退出记录','逐批数据与行数','参数文件','DP','归约上限','直写分界','归约库']
def sequence():
    roots=[base,base.parent/'多卡独立对照'/'raw',base.parent/'多卡独立对照'/'中断现场',base.parent/'桌面独立对照'/'raw']
    for f in (f for r in roots if r.is_dir()for f in sorted(r.rglob('runner.json'))):
        data=json.loads(f.read_bytes())
        cmd=data['cmd']
        def value(flag,default=''):
            return cmd[cmd.index('--'+flag)+1] if '--'+flag in cmd else default
        plan=json.loads(value('speculative-config','{}'))
        records=[]
        for j in sorted(f.parent.glob('*.jsonl')):
            with j.open('rb')as handle:n=sum(bool(x.strip())for x in handle)
            records.append(j.stem+' × '+str(n))
        ready='ready'in data
        rel=f.parent.relative_to(base if f.is_relative_to(base)else base.parent)
        yield [str(rel),data['tag'],len(data['cards']),' / '.join(map(str,data['cards'])),value('tensor-parallel-size'),value('pipeline-parallel-size'),
            data['env'].get('VLLM_PP_LAYER_PARTITION','').replace(',',' / '),cmd[2],data['checkpoint']['config.json'][:18],value('dtype'),value('kv-cache-dtype'),
            value('max-num-seqs'),value('max-model-len'),value('max-num-batched-tokens'),plan.get('method',''),plan.get('num_speculative_tokens',''),
            value('worker-cls'),'是'if ready else'否',format(data['ready'],'.6f')if ready else'',data.get('rc','未记录'),'　'.join(records),'公共环境/推理/'+str(f.relative_to(base.parent)),value('data-parallel-size',1),
            data['env'].get('MP13_ROWS',''),data['env'].get('MP13_CUT',''),Path(data['env'].get('MP13_LIB','libdirect.so' if 'MP13_ROWS' in data['env'] else '')).name]
def generate(out):
    rows=list(sequence())
    assert len({r[0]for r in rows})==len(rows)
    w=csv.writer(out)
    w.writerow(headers)
    for row in rows:
        assert len(headers)==len(row)
        for v in row:
            if isinstance(v,str)and v.startswith(('=','+','-','@')):raise ValueError('unexpected character')
        w.writerow(row)
    print('已检查',len(rows),'次启动记录。含就绪计时',sum(r[17]=='是' for r in rows),'次。',file=sys.stderr)
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8-sig',newline='')
    generate(sys.stdout)
