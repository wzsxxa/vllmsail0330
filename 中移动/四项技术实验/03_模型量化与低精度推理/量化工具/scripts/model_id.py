"""Produce file identifiers without copying any model or tokenizer into the report."""
import hashlib,os,sys,json
from pathlib import Path
def fingerprint(path):
    with path.open('rb') as f:return dict(size=path.stat().st_size,sha256=hashlib.file_digest(f,'sha256').hexdigest())
def relevant(p):
    return p.is_file() and (p.suffix in ('.json','.jinja','.safetensors','.model') or p.name=='merges.txt')
def identify(model):
    return {p.name:fingerprint(p)for p in sorted(Path(model).iterdir())if relevant(p)}
if __name__=='__main__':
    results=Path(__file__).resolve().parents[1]/'results'
    mode=sys.argv[1]
    if mode not in ('hybrid','dense'):raise ValueError(mode)
    dest=results/('checkpoint_'+mode+'.json')
    d=identify(os.environ['MODEL'])
    if '--create' in sys.argv and not dest.exists():
        dest.write_text(json.dumps(d,indent=2))
    else:
        if json.loads(dest.read_text())!=d:raise RuntimeError('Checkpoint mismatch')
    print(mode,'verified',len(d),'files')
