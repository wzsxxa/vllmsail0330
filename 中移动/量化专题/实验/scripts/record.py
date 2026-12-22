"""Create shareable records from a local experiment, retaining only selected service facts."""
import re,platform,subprocess,hashlib,json,sys,os,importlib.metadata as meta
from pathlib import Path
R=Path(__file__).resolve().parents[1]/'results'
def save(file,data):
    file.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
def start(log,tag):
    raw=log.read_text(errors='replace')
    text=re.sub(r'\x1b\[[0-9;]*[a-zA-Z]','',raw)
    def pick(pattern,func=str):
        m=re.search(pattern,text)
        if m:return func(m[1])
    keys=['Using AttentionBackendEnum.','Using FLASH_ATTN attention backend','Using FlashAttention version',
          'TurboQuant is not yet compatible','Setting attention block size','Padding mamba page size',
          'Available KV cache memory','GPU KV cache size','kv lcm block sizes','ZQ paired decoder',
          'Capture set','ValueError: No valid attention backend','ValueError: The resolved KV cache layout',
          'Application startup complete.']
    lines=[]
    for line in text.splitlines():
        for k in keys:
            if k in line:
                msg=line[line.find(k):].strip()
                if msg not in lines:lines.append(msg)
                break
    for l in lines:
        if '/home/' in l or '/model/'in l or '/opt/'in l:raise RuntimeError('Unexpected path')
    data=dict(run=tag,version=pick(r'Initializing a V1 LLM engine \(v([^)]+)\)'),
              started='Application startup complete.'in text,
              peak_sampled_running=max([int(x)for x in re.findall(r'Running: (\d+) reqs',text)],default=None),
              sampled_intervals=len(re.findall(r'Running: (\d+) reqs',text)),
              block=pick('Setting attention block size to ([0-9]+) tokens',int),
              kv_gib=pick(r'Available KV cache memory: ([0-9.]+) GiB',float),
              tokens=pick(r'GPU KV cache size: ([0-9,]+) tokens',lambda x:int(x.replace(',',''))),
              padding_pct=pick(r'Padding mamba page size by ([0-9.]+)%',float),excerpts=lines)
    return data
def environment(version):
    device=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).splitlines()
    libraries={k:meta.version(k)for k in ['vllm','vllm-sail','torch','triton','transformers','safetensors','numpy','requests']}
    return dict(hardware=sorted(set(device)),system=[platform.system(),platform.release(),platform.machine()],python=platform.python_version(),
         python_packages=libraries,engine_version=version,parallelism='TP=1',dtype='bfloat16',gpu_memory_utilization=.84,
         max_num_seqs=16,prefix_cache=False,clock='device events for kernels, time.perf_counter for loopback',
         gsm_sha256='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14',
         ceval_sha256=hashlib.sha256((R/'ce_sources.json').read_bytes()).hexdigest())
if __name__=='__main__':
    logs=Path(os.environ['Z'])/'logs'
    versions=set();n=0
    for arg in sorted(R.glob('*/args.txt')):
        tag=arg.parent.name
        if tag in ('w8','tq'):continue
        file=logs/(tag+'.log')
        if not file.is_file():continue
        d=start(file,tag)
        if not d['started']and tag not in ('skip','route'):
            print('Incomplete',tag);continue
        save(arg.parent/'startup.json',d)
        if d['version']:versions.add(d['version'])
        n+=1
    print(n,versions)
    if len(versions)==1:save(R/'environment.json',environment(versions.pop()))
