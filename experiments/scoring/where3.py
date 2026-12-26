# the mechanism: both scalars are put on the CURRENT device and read from the other one, unsynchronised
import torch
torch.ones(9,device='cuda:0').to('cuda:1'); torch.ones(9,device='cuda:1').to('cuda:0')
from torch.profiler import profile,ProfilerActivity
a=torch.ones(4,4,dtype=torch.bool,device='cuda:1').tril()
torch.where(a,torch.tensor(0.),torch.tensor(float('-inf')))
for cur in (0,1):
    torch.cuda.set_device(cur); b0=[torch.cuda.memory_stats(d)['allocation.all.allocated'] for d in (0,1)]
    m=torch.where(a,torch.tensor(0.),torch.tensor(float('-inf')))
    b1=[torch.cuda.memory_stats(d)['allocation.all.allocated'] for d in (0,1)]
    print('current',cur,'condition on cuda:1 -> allocations on cuda:0, cuda:1:',[y-x for x,y in zip(b0,b1)])
