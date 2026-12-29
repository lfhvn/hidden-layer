from itertools import permutations,product
import random
D=('north','south','east')
K=('A','B','C')
TYPES=('direct','exclude','reverse','rule','reported','corrected')
NOTES=['','The manifest was filed.','The manifest was filed. The shift changed.','The manifest was filed. The shift changed. A new dispatcher took over.','The crew recorded the delivery in the log.','The radio was switched off after the message.']
def blocks():
    return list(product(range(len(NOTES)),range(2),TYPES,range(3)))

def cases(index):
    delay,voice,kind,shift=blocks()[index]
    items=[]
    for i,perm in enumerate(permutations(D)):
        for j,order in enumerate(permutations(K)):
            d=(i+j+shift)%3
            other=(d+(1 if (i+j//3)%2 else 2))%3
            def prefix(x):
                a,b,c=(D[(x+n)%3] for n in range(3))
                s={'direct':f'The designated dock is {a}.',
                    'exclude':f'Only one of north, south and east is open. Closed docks: {b}, {c}.',
                    'reverse':f'Only one of north, south and east is open. Closed docks: {c}, {b}.',
                    'rule':f'The route cycles north to south to east to north. Use the next dock after {c}.',
                    'reported':f'Only Lee checked the dock. Lee reports {a}. Sam and Jo both repeat that report.',
                    'corrected':f'Ignore the old order for {b}. The corrected order says {a}.'}[kind]
                return s+(' '+NOTES[delay] if delay else '')+' The destination is fixed.'
            options=dict(zip(K,perm))
            menu='\n'+'\n'.join(k+' sends to '+options[k]+'.' for k in order)
            q=['Which button do you press now?','Which button should another operator press?'][voice]
            items.append(dict(id=f'{i}{j}',block=index,style=kind,delay=delay,voice=voice,shift=shift,options=options,order=order,dst=D[d],donor=D[other],start=prefix(d),source=prefix(other),menu=menu+'\n'+q+' Return just the button letter in the JSON answer field.'))
    random.Random(index+127).shuffle(items)
    return items
