"""Two-condition confirmation on new services with a new order and no intermediate arms."""
import sys
from plan20 import register
FINAL=(('raw',1,1440,'reference'),('focus',6,640,'grammar'))
SEED3=519637
if __name__=='__main__':register(sys.argv[1],int(sys.argv[2]),FINAL,SEED3,'repair20.py')
