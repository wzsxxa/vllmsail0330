"""Record installed PPU runtime identifiers and hashes of local inputs, without their paths."""
import hashlib,subprocess,sys,json,os,re,importlib.metadata as md
from pathlib import Path
def stamp(f):
    f=Path(f)
    return dict(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
def main():
    v=subprocess.run(['ppu-smi'],stdout=subprocess.PIPE,check=True,text=True).stdout
    runtime=next(s.strip('| ') for s in v.splitlines() if 'Driver Version' in s)
    d=dict(python=sys.version.split()[0],install={k:md.version(k)for k in ['torch','vllm','requests','transformers','tokenizers','safetensors']},
           driver=runtime,compiler=subprocess.check_output(['nvcc','--version'],text=True).splitlines()[-1],
           inputs={n:stamp(os.environ[n])for n in ['CE','GSM']},
           model={n:stamp(Path(os.environ['HYBRID'])/n)for n in ['config.json','tokenizer.json','model.safetensors.index.json']})
    dest=Path('raw/inventory.json');dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
if __name__=='__main__':main()
