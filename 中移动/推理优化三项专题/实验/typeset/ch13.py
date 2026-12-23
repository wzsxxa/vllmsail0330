from serialcheck import serial235
from rangecheck import range235,range_effect
from formatcheck import sortedcheck,invalid_digits,guidereads
from readresults import score_meter
from crosstext import other13
from loadtest import pressure13
from fullscale import large13
from cohorts import hold13
from boundary import boundary13
from response import response13
from sum13 import partial13
from sum13 import cap13,observe13
from sum13 import spread13,last13
from finalmetrics import joint
from first13 import *
from second13 import *
from third13 import *
from fourth13 import *
def build():
    d=Ledger('13')
    for task in (opening13,tensor13,stages13,split13,fabric13,numeric13,route13,balance13,live13,fault13,spread13,last13,cap13,observe13,partial13,response13,boundary13,hold13,large13,other13,pressure13,serial235,score_meter,sortedcheck,invalid_digits,guidereads,range235,range_effect):task(d)
    joint(d,13,'t_b45','t_pair45','t_f45','t_join45','tb67b','tj67b','tj67b')
    d.save()
if __name__=='__main__':build()
