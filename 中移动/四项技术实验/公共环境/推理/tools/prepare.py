"""Materialize an isolated PPU work directory without copying any archived observations or model weights."""
import argparse,shutil,os
from pathlib import Path
archive=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    dest=p.parse_args().directory.expanduser().resolve()
    if dest.is_relative_to(archive) or '\n'in str(dest) or '\n'in str(archive):
        p.error('请指定归档目录以外的新目录')
    dest.mkdir(parents=True,exist_ok=False,mode=0o711)
    dest.chmod(0o711)
    for name in ['src','env','app','tools']:
        shutil.copytree(archive/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for fp in archive.glob('requirements-*.txt'):
        shutil.copyfile(fp,dest/fp.name)
    for d in ['raw','raw/desktop','raw/visits','raw/inventory','raw/train','raw/split','cache','models','logs','datasets','datasets/ceval','datasets/gsm8k','osdata']:
        (dest/d).mkdir(mode=0o700)
    (dest/'.measurement-root').write_text(str(archive)+'\n')
    for d in [dest/'app',dest/'src']:
        d.chmod(0o755)
        for f in d.iterdir():
            if f.is_file():f.chmod(0o644)
    print('已创建',dest)
    print('原始证据保留在',archive/'raw')
if __name__=='__main__':main()
