# torch.where(condition on one GPU, CPU scalar, CPU scalar) while another GPU is the current device. No model.
import torch,sys
print(torch.__version__,torch.version.cuda, torch.cuda.device_count())
def mask(L,dev):
    i=torch.arange(L,device=dev); a=i[None]<=i[:,None]
    return a[None,None], torch.where(a[None,None]>0, torch.tensor(0.0), torch.tensor(float('-inf')))
def good(a,m): return bool(((m==0)==a).all() and (torch.isinf(m)==~a).all())
def busy(dev,n):  # queue work, do not wait
    x=torch.randn(3000,3000,device=dev)
    for _ in range(n): x=x@x*1e-4
    return x
for cur in (0,1):
  for dev in ('cuda:0','cuda:1'):
    for load in ('idle','target busy','other busy','both busy'):
        torch.cuda.set_device(cur); bad=0; ex=None
        for it in range(400):
            o='cuda:1' if dev=='cuda:0' else 'cuda:0'
            keep=[busy(d,6) for d,w in ((dev,'target'),(o,'other')) if load.startswith(w) or load=='both busy']
            a,m=mask(300+it%100,dev)
            if not good(a,m): bad+=1; ex=ex or (it,sorted(set(m.flatten()[:50].tolist()))[:3])
            del a,m,keep
        print(f'current cuda:{cur}, tensors on {dev}, {load}: wrong {bad}/400',ex or '',flush=True)
