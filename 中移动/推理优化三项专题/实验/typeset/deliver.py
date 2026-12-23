"""Assemble the readable documents and the offline index in one directory."""
from markup import write_one
from overview import info,overview,names,BASE
import sys,shutil,json,hashlib
from pathlib import Path
def bundle(dest,chs):
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    allfiles=set()
    for ch in chs:
        note=info(ch)
        write_one(dest/'Markdown',ch)
        release=BASE/'typeset'/str(ch)/'release'
        for e,src in (('docx','chapter.docx'),('pdf','chapter.pdf'),('xlsx','evidence.xlsx')):
            name=note['files'][e]
            if name in allfiles or name!=Path(name).name:raise ValueError(name)
            shutil.copyfile(release/src,dest/name)
            allfiles.add(name)
            print(name,(dest/name).stat().st_size)
    if set(chs)==set(names):
        from brief import Brief
        overview(dest/'三项实测速览.html')
        Brief(False).save(dest/'三项技术实测摘要.pdf')
        from browse import bind
        bind(dest/'三项专题合订本.pdf',dest)
    return allfiles
if __name__=='__main__':
    bundle(sys.argv[1],[int(x)for x in sys.argv[2:]]or list(names))
