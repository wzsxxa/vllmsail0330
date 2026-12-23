"""Diagnostic only. Six fixed format commands from four earlier tasks.
No free document text, guesses from the evaluator or generated program is executed.
"""
def cases():
    def para(i):
        return ['select','paragraph',i,i]
    size=['size',12]
    one=['spacing',1]
    two=['spacing',2]
    half=['spacing',1.5]
    save=['save']
    first=[para(1),one,size,para(2),two,size]
    return [('b21acd93','flexA_joint',[[para(1),size,one,para(2),size,two],
                     [size,half,para(3),size,half,save]]),
            ('b21acd93','scopeA_ui',[first,[half,size,para(3),half,size,save]]),
            ('b21acd93','scopeA_joint',[first,[para(3),half,size,save]]),
            ('15aece23','scopeA_joint',[[['move',2,'title',127,150],save]]),
            ('edb61b14','scopeA_joint',[[['font',5,'all','Times New Roman'],save]]),
            ('57667013','scopeA_joint',[[['color',5,'text','FFFF00'],save]])]
