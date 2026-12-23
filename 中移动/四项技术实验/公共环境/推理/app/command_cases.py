"""Use an independent, headless LibreOffice process with original input copies.
This script only executes a fixed command list. Never run it as part of the live benchmark.
"""
from pathlib import Path
from command_set import cases
import bridge as b
from scopeedit import Versioned,Checked,Observed,ByRole,BadAction
import json,shutil,sys,time,hashlib,re

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(ix,key,origin,script,guarded):
    folder,=list((Path.home()/'source').glob(key+'-*'))
    spec=json.loads((folder/'task.json').read_text())
    src=folder/spec['name']
    assert src.is_file() and src.parent==folder and not src.is_symlink()
    out=b.home/(str(ix)+'-'+str(guarded))
    out.mkdir()
    copy=out/src.name
    shutil.copyfile(src,copy)
    signature=sha(src)
    doc=b.load(copy)
    try:
        is_pres=doc.supportsService('com.sun.star.presentation.PresentationDocument')
        assert is_pres==(key!='b21acd93')
        cls=((Observed,ByRole) if is_pres else (Checked,Versioned))[guarded]
        editor=cls(doc)
        recorded=[]
        for batch in script:
            for cmd in batch:
                try:
                    response=editor.apply(cmd)
                    status=('role' if response.startswith('role resolved:') else
                            'conflict' if response.startswith('protected prior setting:') else
                            'saved' if editor.saved else 'ok')
                except BadAction as exc:
                    assert 'use show before' in str(exc)
                    status='page'
                recorded.append(status)
                if status in ('page','saved'):break
        saved=editor.saved
    finally:
        doc.setModified(False)
        doc.close(True)
    assert sha(src)==signature
    if not saved:assert sha(copy)==signature
    return dict(id=folder.name,ix=ix,arm=guarded,mode=cls.__name__,origin=origin,
                commands=script,statuses=recorded,saved=saved,inhash=signature,outhash=sha(copy))

def main(name):
    assert re.fullmatch(r'review[a-f0-9]{16}',name)
    b.home=Path.home()/name
    b.home.mkdir()
    (b.home/'pipe').write_text(name)
    for i in range(100):
        try:
            desk=b.connect()
            break
        except Exception:
            if i==99:raise
            time.sleep(.25)
    try:
        rows=[run(ix,*item,arm)for ix,item in enumerate(cases())for arm in (0,1)]
        (b.home/'commands.json').write_text(json.dumps(rows))
    finally:
        desk.terminate()

if __name__=='__main__':main(sys.argv[1])
