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
        c.run([batch[i]],pixels=px[i:i+1])                # work still queued on cuda:0, as between checks
        g=prefix(i); wrong=not all(torch.equal(a.cpu(),b) for p,r in zip(g,ref[i]) for a,b in zip(p,r)); del g; bad+=wrong
        c.run([batch[i]],pixels=px[i:i+1])
        o=c.run([batch[i]],pixels=px[i:i+1]).cpu(); img+=not torch.equal(o,clean[i]); worst=max(worst,rms(o-clean[i])/rms(clean[i]))
    print(f'{name} round {rnd} {w}: wrong prefixes {bad}/60, wrong images {img}/60, worst image error {worst:.3f}',flush=True)
