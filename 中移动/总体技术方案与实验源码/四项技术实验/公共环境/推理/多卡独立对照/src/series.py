"""Run a finite sequence of tests. Only stops servers with our own runner file."""
import subprocess,sys,json,os,time
from pathlib import Path
import measure
def ctl(old):
    return json.loads((Path('raw')/old/'runner.json').read_text())
def stop(tag):
    p=Path('raw')/tag
    if 'rc'in ctl(tag):return
    (p/'STOP').touch()
    for _ in range(140):
        if 'rc'in ctl(tag):time.sleep(4);return
        time.sleep(1)
    raise TimeoutError(tag)
