# Lost or wrong text on saved released-model outputs, through the real batch_control and batch_invariance.
import sys; sys.path[:0]=[sys.argv[1]+'/tests/pixeltair',sys.argv[1]]
import types, torch, checks as C
from checks import Checks, cell_errors
D='/work/pixeltair_runs/diagnosis/'
d=torch.load(D+'real_bfloat16.pt'); N='without text'
A={'bind':d['inference','bind'],'global_seq':d['inference','global_seq'],N:d['inference','no text']}
g=torch.Generator().manual_seed(0)
def background(x): # cells as measured in pairs: median 0.5 %, p99 3.3 %, at most 6 %
    size=(0.005*torch.exp(0.81*torch.randn((8,1,16,16),generator=g))).clamp(max=.06)
    size=size.repeat_interleave(32,2).repeat_interleave(32,3)
    return x+size*x.square().mean((-3,-2,-1),keepdim=True).sqrt()*torch.randn(x.shape,generator=g)
def verdict(f):
    try: f(); return 'PASSED'
    except AssertionError as e: return 'rejected: '+str(e)[:110]
def replay(edit):
    alone={k:v.clone() for k,v in A.items()}; pair={k:background(v) for k,v in A.items()}
    edit(alone,pair); c=object.__new__(Checks)
    c.real_batches=lambda *a: iter([(k,alone[k],pair[k],0)[:n] for k in(N,'bind','global_seq')])
    return verdict(lambda: c.batch_control(None,None))
n=3 if 'r12' in sys.argv[1] else 4
print('clean:',replay(lambda *x:None))
for t in ('bind','global_seq'):
    for i in range(8):
        size=float(cell_errors(A[t][i],A[N][i]).max())
        out=[]
        for where in ('alone','pair'):   # rounded: not bitwise the output without text, whose exact case check_differs has
            out.append(where+' '+replay(lambda al,p: (al if where=='alone' else p)[t].__setitem__(i,A[N][i]+1e-5))[:22])
        print(f'{t:10} image {i} effect {size:.4f}:',' | '.join(out))
M=torch.load(D+'measure_bfloat16.pt')['imgs']
for mode in('inference','training'):
  for t in('bind','global'):
    for lost in ('nothing','alone','batch','both'):
        c=object.__new__(Checks); c.device='cpu'; c.cell_tolerance=.15; state={}
        c.configure=lambda **k: state.update(t='global' if k.get('mode') else 'bind')
        def run(texts=None,pixels=None):
            batch='batch' if len(pixels)==3 else 'alone'
            key='plain' if texts is None or (state['t']==t and lost in(batch,'both')) else state['t']
            x=M['inference' if key=='plain' else mode,key,batch,0]
            if batch=='batch': return x
            i=next(i for i in range(3) if torch.equal(pixels[0],C.fixed_pixels(512,512,3)[i])); return x[i:i+1]
        c.run=run
        print(mode,'batch_invariance',t,'lost:',lost,verdict(c.batch_invariance))
