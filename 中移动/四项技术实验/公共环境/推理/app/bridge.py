"""Local office desktop bridge. Run under the private test account."""
from pathlib import Path
from time import perf_counter as clock
import os,json,time,shutil,subprocess,hashlib,re,sys,io,base64,math
from PIL import ImageGrab,Image
import uno
from com.sun.star.beans import PropertyValue
from com.sun.star.document.MacroExecMode import NEVER_EXECUTE
from com.sun.star.document.UpdateDocMode import NO_UPDATE
home=Path.home()
def prop(k,v):
    x=PropertyValue();x.Name=k;x.Value=v;return x
def address(f):return uno.systemPathToFileUrl(str(f.resolve()))
def connect():
    global ctx,sm,desk
    ctx0=uno.getComponentContext()
    res=ctx0.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver',ctx0)
    ctx=res.resolve("uno:pipe,name="+(home/'pipe').read_text().strip()+";urp;StarOffice.ComponentContext")
    sm=ctx.ServiceManager
    desk=sm.createInstanceWithContext('com.sun.star.frame.Desktop',ctx)
    return desk
def capture(width=1440):
    img=ImageGrab.grab(xdisplay=os.environ['DISPLAY'])
    if width<img.width:img=img.resize((width,round(img.height*width/img.width)),Image.Resampling.LANCZOS)
    return img
def load(f):
    p=[prop('Hidden',False),prop('ReadOnly',False),prop('MacroExecutionMode',NEVER_EXECUTE),prop('UpdateDocMode',NO_UPDATE),prop('Silent',True)]
    doc=desk.loadComponentFromURL(address(f),'_blank',0,tuple(p))
    if not doc or doc.isReadonly():raise RuntimeError('Could not open the task file for editing')
    return doc
def window():
    return subprocess.run(['xdotool','getactivewindow','getwindowname'],capture_output=True,text=True).stdout.strip()
if __name__=='__main__':
    connect()
    print('office ready',flush=True)
    f=home/'Desktop'/'sample.docx'
    d=load(f)
    time.sleep(.7)
    print(window(),d.Text.String[:45],flush=True)
    capture().save(home/'office_before.png')
    cur=d.Text.createTextCursor()
    cur.gotoStart(False);cur.gotoEndOfParagraph(True)
    print(cur.String[:30],cur.ParaAdjust,flush=True)
    cur.ParaAdjust=3
    d.CurrentController.select(cur)
    d.store()
    time.sleep(.25)
    capture().save(home/'office_after.png')
    print(cur.ParaAdjust,flush=True)
    d.close(True)
