# Faults put into the REAL outputs of single images and pairs (real_pairs_bfloat16.pt), through batch_control.
import sys; sys.path[:0]=[sys.argv[1]+'/tests/pixeltair',sys.argv[1]]
import torch
from checks import Checks, cell_errors
O=torch.load('/work/pixeltair_runs/diagnosis/real_pairs_bfloat16.pt')['out']
N='no text'
def verdict(order,edit=None):
    out={(t,a):O['inference',t,k].clone() for t in(N,'bind','global_seq') for a,k in(('alone','alone'),('pair',order))}
    if edit: edit(out)
    c=object.__new__(Checks)
    c.real_batches=lambda *a:iter([('without text' if t==N else t,out[t,'alone'],out[t,'pair'],0) for t in(N,'bind','global_seq')])
    try: return c.batch_control(None,None,*([None] if "r14" not in sys.argv[1] else []))
    except AssertionError as e: return 'rejected: '+str(e)[:90]
for order in('pairs','shifted'):
    r=verdict(order); print('clean',order,r if isinstance(r,str) else {t:{k:v for k,v in x.items() if k in('max','shares','cells')} for t,x in r.items()})
for t,i,cell in(('bind',5,(9,5)),('global_seq',6,(2,2)),('global_seq',0,(13,11))):
    for side in('pair','alone'):
        def edit(o):
            s=(i,slice(None),slice(32*cell[0],32*cell[0]+32),slice(32*cell[1],32*cell[1]+32)); o[t,side][s]=o[N,side][s]
        r=verdict('pairs',edit); print('reviewer cell',t,i,cell,side,r if isinstance(r,str) else 'ACCEPTED')
def weaker(o):
    for side,f in(('alone',.3),('pair',1/3)): o['bind',side]=o[N,side]+f*(o['bind',side]-o[N,side])
r=verdict('pairs',weaker); print('bind attenuated to a third',r if isinstance(r,str) else 'ACCEPTED')
for t in('bind','global_seq'):
    for lo,hi in((.05,.1),(.1,.12),(.12,.15),(.15,9)):
        for side in('pair','alone'):
            e=cell_errors(O['inference',t,'pairs' if side=='pair' else side],O['inference',N,'pairs' if side=='pair' else side]); n=ok=0
            todo=((e>=lo)&(e<hi)).nonzero().tolist()
            for i,r_,c_ in todo:
                def edit(o):
                    s=(i,slice(None),slice(32*r_,32*r_+32),slice(32*c_,32*c_+32)); o[t,side][s]=o[N,side][s]
                n+=1; ok+=isinstance(verdict('pairs',edit),str)
            print(f'{t}: a cell with effect {lo}-{hi} lost {side}: rejected {ok} of {n} tried ({len(todo)} cells)',flush=True)
# every cell: the largest correct effect whose one-sided loss is accepted
for t in('bind','global_seq'):
    accepted=[]
    for side in('pair','alone'):
        k='pairs' if side=='pair' else side; e=cell_errors(O['inference',t,k],O['inference',N,k])
        for i,r_,c_ in (e>=.08).nonzero().tolist():
            def edit(o):
                s=(i,slice(None),slice(32*r_,32*r_+32),slice(32*c_,32*c_+32)); o[t,side][s]=o[N,side][s]
            if not isinstance(verdict('pairs',edit),str): accepted.append((round(float(e[i,r_,c_]),4),i,r_,c_,side))
    print(t,'accepted losses',len(accepted),'largest',sorted(accepted)[-5:],flush=True)
