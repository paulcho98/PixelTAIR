import torch,sys
case=sys.argv[1]; L0=300
cur,dev={'same0':(0,0),'other':(0,1),'other_current1':(1,1),'reverse':(1,0),'cpu_built':(0,1),'tensor_scalars':(0,1),'peer_ready':(0,1),'peer_busy':(0,1)}[case]
torch.cuda.set_device(cur); dev=f'cuda:{dev}'; bad=0; vals=set()
if case.startswith('peer'):  # a cross-GPU copy switches peer access on
    torch.ones(9,device='cuda:0').to('cuda:1'); torch.ones(9,device='cuda:1').to('cuda:0')
for it in range(300):
    if case=='peer_busy':
        x=torch.randn(3000,3000,device='cuda:0')
        for _ in range(6): x=x@x*1e-4
    L=L0+it%100; i=torch.arange(L,device='cpu' if case=='cpu_built' else dev); a=(i[None]<=i[:,None])[None,None]
    z,n=torch.tensor(0.0),torch.tensor(float('-inf'))
    if case=='tensor_scalars': z,n=z.to(dev),n.to(dev)
    m=torch.where(a>0,z,n)
    if case=='cpu_built': m,a=m.to(dev),a.to(dev)
    ok=bool(((m==0)==a).all() and (torch.isinf(m)==~a).all()); bad+=not ok
    if not ok: vals|=set(m[a][:3].tolist())|set(m[~a][:3].tolist())
print(f'{case:16} wrong masks {bad}/300',sorted(vals,key=str)[:5])
