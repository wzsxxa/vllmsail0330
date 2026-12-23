from booklet import *
import openpyxl as ox
def same(a,b):
    if isinstance(a,(float,int))and isinstance(b,(float,int)):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    if a=='':a=None
    if b=='':b=None
    return a==b
def verify(f):
    errs=[];cnt=0;compared=0
    book=ox.load_workbook(f,data_only=True,read_only=True)
    assert book.sheetnames==['数据索引']+[k['name']for k in sheets]
    for k in sheets:
        sh=book[k['name']]
        rows=list(sh.values)[4:]
        assert len(rows)==len(k['rows']),(k['name'],len(rows))
        for r,(orig,test) in enumerate(zip(k['rows'],rows),5):
            for c,(a,b)in enumerate(zip(orig,test)):
                if isinstance(a,tuple):
                    a=a[2];cnt+=1
                if not same(a,b):errs.append((k['name'],col(c)+str(r),a,b))
                compared+=1
    print(f,compared,'cells',cnt,'formulas',len(errs),'errors',collections.Counter(t[0]for t in errs),errs[:8])
    return errs
if __name__=='__main__':
 for f in sys.argv[1:]:verify(f)
