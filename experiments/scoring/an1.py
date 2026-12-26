import torch
def cell(a,b):
    s=torch.nn.functional.avg_pool2d((a-b).square().float(),32).mean(-3); return (s/b.float().square().mean((-3,-2,-1),keepdim=True)[...,0]).sqrt()
D={n:torch.load(f'measure_{n}.pt')['imgs'] for n in('float32','bfloat16')}
for n,I in D.items():
    keys=list(I)
    for tn in('global','bind'):
        ref=I['inference',tn,'alone',0]
        for k in keys:
            if k[1]!=tn or k[2]=='copies': continue
            e=cell(I[k],ref); print(n,k,[f"{x.max():.2e}/{x.median():.1e}" for x in e], 'bitwise' if torch.equal(I[k],ref) else '')
        for k in keys:
            if k[1]==tn and k[2]=='copies':
                x=I[k]; print(n,k,'copies equal',[torch.equal(x[0],x[j]) for j in(1,2)],'vs alone',[f"{v.max():.2e}" for v in cell(x,ref[k[3]:k[3]+1])])
    p=cell(I['inference','plain','batch',0],I['inference','plain','alone',0]); print(n,'plain batch vs alone',[f"{x.max():.2e}/{x.median():.1e}" for x in p], 'modes equal',torch.equal(I['inference','plain','batch',0],I['training','plain','batch',0]))
for tn in('global','bind'): print('bf16 vs f32',tn,[f"{x.max():.2e}/{x.median():.1e}" for x in cell(D['bfloat16']['inference',tn,'alone',0],D['float32']['inference',tn,'alone',0])])
