from common import *
import scalesr.models.text as T, time
name=sys.argv[1]; pipe,c=load(getattr(torch,name)); m=c.model
px=fixed_pixels(512,512,3).to('cuda:0'); batch=[ITEMS,[],ITEMS[:1]]
orig=T.encode_prompt; kept=[]
def keeping(model,ids):
    r=orig(model,ids); kept.append(r); return r
def cond(items): 
    with torch.inference_mode(), c.context():
        cache=prompt_prefix_cache(m,c.ids.expand(1,-1)); return m.conditioner(m,[items],cache,374,GRID)[0]
c.configure(mode='global_seq',slot='user')
def cpu(l): return [(k.cpu(),v.cpu()) for k,v in l]
# reference: source tensors read back through the host
T.encode_prompt=keeping; refs={}
for i in (0,2):
    kept.clear(); cond(batch[i]); torch.cuda.synchronize(0); torch.cuda.synchronize(1); refs[i]=cpu(kept[0])
def differs(l,ref):
    out=[]
    for n,(p,q) in enumerate(zip(l,ref)):
        for w,a,b in (('k',p[0],q[0]),('v',p[1],q[1])):
            a=a.cpu()
            if not torch.equal(a,b):
                d=a!=b; out.append((n,w,int(d.sum()),d.numel(),round(float((a[d]==0).float().mean()),2),sorted(set(d.nonzero()[:,2].tolist()))[:3],len(set(d.nonzero()[:,2].tolist()))))
    return out
def trial(label,keep,n,image):
    T.encode_prompt=keeping if keep else orig; bad=src=0; 
    for it in range(n):
        i=(0,2)[it%2]; kept.clear()
        l=cond(batch[i])
        if keep:
            s=differs(kept[0],refs[i]); src+=bool(s)
            if s and src<3: print('   SOURCE differs',it,i,s[:3],len(s),flush=True)
        d=differs(l,refs[i]); bad+=bool(d)
        if d and bad<4: print('  ',label,'it',it,'sample',i,'tensors wrong',len(d),'of 84, first',d[:4],flush=True)
        if image: c.run([batch[i]],pixels=px[i:i+1])
    print(name,label,'wrong prefixes',bad,'of',n,'| wrong at the source',src,flush=True)
trial('keep source alive',True,60,False)
trial('source freed',False,60,False)
trial('source freed + image between',False,60,True)
trial('keep + image between',True,60,True)
