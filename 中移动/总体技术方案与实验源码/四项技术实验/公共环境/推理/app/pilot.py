import docx,openpyxl,os,json,sys
from pathlib import Path
files=[]
for tag,task in [('retryA','Right align the second paragraph.'),('retryB','Create a new worksheet named Orders, merge cells A1:C1 and put the heading Monthly Usage into the merged cell.')]:
    p=Path('app/desk/source')/tag;p.mkdir(exist_ok=True)
    if tag=='retryA':
        f=p/'pilot.docx';d=docx.Document()
        d.add_paragraph('Deployment notes')
        d.add_paragraph('Quarterly network report')
        d.add_paragraph('Data for the last quarter is still being reviewed.');d.save(f)
    else:
        f=p/'pilot.xlsx';d=openpyxl.Workbook();d.active.append(['Location','Cases','Updated'])
        for n in range(6):d.active.append(['zone'+str(n),n*3,n+40])
        d.save(f)
    (p/'task.json').write_text(json.dumps(dict(name=f.name,instruction=task,domain='pilot')))
    for x in [*p.iterdir(),p]:os.chown(x,54193,54193)
    for mode,cap,w in [('single',1,1440),('bundle',6,1440),('compact',6,960)]:
        files.append([sys.argv[1]+'_'+mode,tag,27512,cap,w,True])
f=Path('app/pilot.json');f.write_text(json.dumps(files));f.chmod(0o644)
