"""Advise the kernel unused local experiment weights are not needed in page cache. Never truncate data."""
import os,sys
from pathlib import Path
root=Path.cwd()/'models'
for name in sys.argv[1:]:
    assert name in ('k16','main235','ds16','ds16_perm','ds16_select','state2','gl9','middle','ds27','latent','draft','draft_aligned')
    n=0
    for p in (root/name).glob('*.safetensors'):
        if not p.is_file()or p.is_symlink()or p.resolve().parent!=root/name:continue
        with p.open('rb')as fd:
            os.fdatasync(fd.fileno())
            os.posix_fadvise(fd.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        n+=p.stat().st_size
    print(name,round(n/2**30,1),flush=True)
