# the five replays of G2A-R11-01 on saved released-model outputs, through the real batch_control
import sys; sys.path[:0]=[sys.argv[1]+'/tests/pixeltair',sys.argv[1]]
import torch, checks as C
from checks import Checks, cell_errors
d=torch.load('/work/pixeltair_runs/diagnosis/real_bfloat16.pt'); I=d['ids']
A={'bind':d['inference','bind'],'global_seq':d['inference','global_seq'],'without text':d['inference','no text']}
g=torch.Generator().manual_seed(0)
def background(x): # 0.52 % of the image RMS in every cell, as batching measured in the median
    return x+0.0052*x.square().mean((-3,-2,-1),keepdim=True).sqrt()*torch.randn(x.shape,generator=g)
def cellmax(t,i):
    r,c=divmod(int(cell_errors(A[t][i],A['without text'][i]).argmax()),16); return (slice(None),slice(32*r,32*r+32),slice(32*c,32*c+32))
def replay(edit):
    alone={k:v.clone() for k,v in A.items()}; pair={k:background(v) for k,v in A.items()}
    edit(alone,pair)
    c=object.__new__(Checks); c.real_batches=lambda *a: iter([(k,alone[k],pair[k]) for k in('without text','bind','global_seq')])
    try: c.batch_control(None,None); return 'PASSED'
    except AssertionError as e: return 'rejected: '+str(e)
n={x:i for i,x in enumerate(I)}; a,b,e=n['sa_828454_crop_0'],n['sa_828320_crop_0'],n['sa_828876_crop_1']; N='without text'
def s1(i): return lambda al,p: al['bind'].__setitem__(i,A[N][i])
def s2(t): return lambda al,p: p[t][b].__setitem__(cellmax(t,b),A[N][b][cellmax(t,b)])
print('clean:',replay(lambda *x:None))
for k,f in {'454 standalone bind = no text':s1(a),'320 standalone bind = no text':s1(b),'320 strongest bind cell':s2('bind'),'320 strongest global cell':s2('global_seq'),'876 paired bind = global':lambda al,p: p['bind'].__setitem__(e,A['global_seq'][e])}.items(): print(f'{k:32}',replay(f))
