import sys; sys.path[:0]=['/work/ScaleSR/tests/pixeltair','/work/ScaleSR']
import torch, itertools
from checks import cell_errors
F=torch.nn.functional
def cells(x): return F.avg_pool2d(x.float(),32).sum(-3)
for dt in ('bfloat16','float32'):
    O=torch.load(f'/work/pixeltair_runs/diagnosis/real_pairs_{dt}.pt'); C=O['cells']; O=O['out']
    print('==',dt,'training==inference',all(torch.equal(O['inference',t,a],O['training',t,a]) for _,t,a in O if _=='inference'))
    for t in ('no text','bind','global_seq'):
        for a in ('pairs','shifted'):
            e=cell_errors(O['inference',t,a],O['inference',t,'alone']); print(t,a,'max',[round(float(v),3) for v in e.amax((-2,-1))],'p99',round(float(e.flatten().quantile(.99)),4))
    for t in ('bind','global_seq'):
        for clear in (.1,.15):
          for ctl in ('own','alone'):
            lo=[];n=0
            for a in ('pairs','shifted'):
                p0,p1=O['inference','no text','alone'],O['inference','no text',a]
                x0,x1=O['inference',t,'alone'],O['inference',t,a]
                if ctl=='alone': p1=p0
                for (x,p),(y,q) in (((x0,p0),(x1,p1)),((x1,p1),(x0,p0))):
                    d,g=x-p,y-q; s=cells(d*g)/cells(d*d); m=cell_errors(x,p)>=clear
                    lo+=s[m].tolist(); n+=int(m.sum())
            lo.sort(); print(t,'clear',clear,'control',ctl,'cells',n,'lowest',[round(v,3) for v in lo[:5]],'highest',[round(v,3) for v in lo[-4:]])
    for mode,b in itertools.product(('inference','training'),(1,2)):
        names=[k[1] for k in C if k[0]==mode and k[2]==b]
        eq=[(x,y,i) for x,y in itertools.combinations(names,2) for i in range(b) if torch.equal(C[mode,x,b][i],C[mode,y,b][i])]
        print('cells',mode,b,len(names),'equal:',eq,'closest',sorted((round(float(cell_errors(C[mode,x,b],C[mode,y,b]).amax((-2,-1)).min()),4),x,y) for x,y in itertools.combinations(names,2))[:3])
