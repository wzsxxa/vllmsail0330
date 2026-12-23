from pathlib import Path
import pymupdf as f
import sys,math
folder=Path(sys.argv[1]);src=f.open(folder/'chapter.pdf')
out=f.open()
pages=[int(i)for i in sys.argv[2:]]
cols=min(3,len(pages));rows=math.ceil(len(pages)/cols)
r=src[0].rect
factor=min(1.15,1320/(cols*r.width),1700/(rows*r.height))
page=out.new_page(width=cols*(r.width+6),height=rows*(r.height+6))
for i,n in enumerate(pages):
    pos=f.Point((i%cols)*(r.width+6),i//cols*(r.height+6))
    box=f.Rect(pos,pos+f.Point(r.width,r.height))
    page.show_pdf_page(box,src,n-1)
    page.draw_rect(box,color=(.74,.75,.8),width=1.6)
page.get_pixmap(matrix=f.Matrix(factor,factor)).save(folder/'tile.png')
