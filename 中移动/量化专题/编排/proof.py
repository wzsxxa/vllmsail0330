from pathlib import Path
import pymupdf,os,sys
from PIL import Image
Z=Path(os.environ['Z'])
doc=pymupdf.open(Z/((sys.argv[1] if len(sys.argv)>1 else 'chapter')+'.pdf'))
for j in range(0,len(doc),12):
    tile=Image.new('RGB',(4*307,3*431),'#ccd2db')
    for i in range(12):
        if j+i>=len(doc):break
        pg=doc[i+j].get_pixmap(matrix=pymupdf.Matrix(.5,.5),alpha=False)
        small=Image.frombytes('RGB',[pg.width,pg.height],pg.samples)
        tile.paste(small,((i%4)*307+4,i//4*431+4))
    tile.save(Z/('set'+str(j//12)+'.png'))
