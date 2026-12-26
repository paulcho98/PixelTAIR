# same process, same state: the shipped mask against two ways to build it correctly
from common import *
import scalesr.models.text as T
name=sys.argv[1]; pipe,c=load(getattr(torch,name)); m=c.model; N=T.native; orig=N.create_block_causal_mask
px=fixed_pixels(512,512,3).to('cuda:0'); batch=[ITEMS,[],ITEMS[:1]]
def on_device(index):
    with torch.cuda.device(index.device): return orig(index)
ways={'shipped':orig,'built on the CPU':lambda i: orig(i.cpu()).to(i.device),'current device set':on_device}
c.configure(mode='global_seq',slot='user'); ids={i:m.conditioner.global_tokens(batch[i]) for i in (0,2)}
def prefix(i):
    with torch.inference_mode(), c.context(): return T.encode_prompt(m,torch.tensor([ids[i]],device='cuda:1'))
N.create_block_causal_mask=ways['built on the CPU']; ref={i:[(k.cpu(),v.cpu()) for k,v in prefix(i)] for i in ids}
clean={i:c.run([batch[i]],pixels=px[i:i+1]).cpu() for i in ids}
for rnd in range(2):
  for w,f in ways.items():
    N.create_block_causal_mask=f; bad=img=0; masks=0; worst=0
    for it in range(60):
        i=(0,2)[it%2]
        M=f(torch.arange(len(ids[i]),device='cuda:1')); T_=torch.ones(M.shape[-1],M.shape[-1],dtype=torch.bool).tril(); q=M[0,0].cpu(); masks+=not bool(((q==0)==T_).all() and (torch.isinf(q)==~T_).all())
        g=prefix(i); bad+=not all(torch.equal(a.cpu(),b) for p,r in zip(g,ref[i]) for a,b in zip(p,r)); del g
        o=c.run([batch[i]],pixels=px[i:i+1]).cpu(); img+=not torch.equal(o,clean[i]); worst=max(worst,rms(o-clean[i])/rms(clean[i]))
    print(f'{name} round {rnd} {w}: wrong masks {masks}/60, wrong prefixes {bad}/60, wrong images {img}/60, worst image error {worst:.3f}',flush=True)
