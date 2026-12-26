# raw cross-GPU copies, no model: is what arrives what was sent?
import torch,sys,itertools
torch.manual_seed(0)
bad={}
for src,dst in itertools.permutations(range(torch.cuda.device_count()),2):
    n=0; tot=0
    for it in range(300):
        size=[1,8,int(torch.randint(4,500,())),128]
        dt=torch.float32 if it%2 else torch.bfloat16
        layers=[torch.randn(size,device=f'cuda:{src}').to(dt) for _ in range(84)]
        moved=[x.to(f'cuda:{dst}') for x in layers]
        for a,b in zip(layers,moved):
            tot+=1; ok=torch.equal(a.cpu(),b.cpu())
            if not ok:
                n+=1
                if n<4: d=(a.cpu()!=b.cpu()); print(src,dst,it,size,dt,'wrong elements',int(d.sum()),'of',d.numel(),'zeros there',float((b.cpu()[d]==0).float().mean()),flush=True)
    print(f'visible {src}->{dst}: {n} wrong of {tot}',flush=True)
