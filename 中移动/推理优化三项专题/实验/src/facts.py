"""Collect installed platform identifiers without usernames, access tokens or network configuration."""
import sys,json,platform,re,subprocess,os
from pathlib import Path
from importlib import metadata
packages=['torch','torchvision','vllm','vllm-sail','transformers','tokenizers','safetensors','triton','requests']
ids={k:metadata.version(k)for k in packages}
files={}
lib=Path(os.environ['VLIB'])
import hashlib
for name in ['config/speculative.py','v1/worker/gpu_model_runner.py','v1/worker/gpu/model_runner.py','v1/core/sched/scheduler.py','v1/core/kv_cache_manager.py','v1/worker/gpu/spec_decode/dspark/speculator.py','v1/worker/gpu/spec_decode/mtp/speculator.py','model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py']:
    f=lib/name
    files[name]=hashlib.sha256(f.read_bytes()).hexdigest()if f.is_file()else None
s=Path('raw/s_ref/service.log').read_text(errors='ignore')
rev=re.search(r'Initializing a V1 LLM engine \(([^)]+)\)',s)[1]
cpuname=next(x.split(':',1)[1].strip()for x in open('/proc/cpuinfo')if x.startswith('model name'))
out=dict(cpu=cpuname,threads=os.cpu_count(),linux=platform.release(),arch=platform.machine(),python=sys.version.split()[0],packages=ids,
    runtime=rev,libs=files,repo=subprocess.check_output(['git','-C',os.environ['REPO'],'rev-parse','HEAD'],text=True).strip())
Path('raw/inventory/platform.json').write_text(json.dumps(out,indent=1))
