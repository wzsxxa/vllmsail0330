from crosstext import other11
from archcheck import archfull,metrics11
from cohorts import hold11
from boundary import boundary11
from response import response11
from first11 import *
from second11 import *
from third11 import *
from fourth11 import *
from finalmetrics import *
def build():
    d=Ledger('11')
    for task in (opening,io,graphs,cpu,ar,mtp,blocks,jumbo,family,verified,trace_rows,last11,fixed11,response11,boundary11,archfull,metrics11,hold11,other11): task(d)
    d.save()
if __name__=='__main__':build()
