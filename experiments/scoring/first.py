# the first tensor of the understanding pass that differs, with images restored in between
from common import *
import scalesr.models.text as T
name=sys.argv[1]; pipe,c=load(getattr(torch,name)); m=c.model
N=T.native; px=fixed_pixels(512,512,3).to('cuda:0'); batch=[ITEMS,[],ITEMS[:1]]
c.configure(mode='global_seq',slot='user'); seen=[]; on=[False]
mk=N.create_block_causal_mask
def mask(index):
    r=mk(index)
    if on[0]: seen.append(('index',index)); seen.append(('mask',r))
    return r
N.create_block_causal_mask=mask
L=m.language_model.model.layers
def hook(n): 
    def f(mod,a,k,o):
        if on[0]:
            for j,x in enumerate(o if isinstance(o,tuple) else (o,)):
                if torch.is_tensor(x): seen.append((f'{n}[{j}]',x))
    return f
m.language_model.model.embed_tokens.register_forward_hook(hook('embed'),with_kwargs=True)
for i in (0,1):
    for n,s in L[i].named_modules():
        if n and 'mot_gen' not in n: s.register_forward_hook(hook(f'{i}.{n}'),with_kwargs=True)
# eager attention internals
import scalesr.third_party.sensenova_u1.modeling_qwen3 as Q
eager=Q.eager_attention_forward
def ea(module,query,key,value,attention_mask,scaling,**kw):
    r=eager(module,query,key,value,attention_mask,scaling,**kw)
    if on[0] and module.layer_idx==0: seen.extend([('q',query),('k',key),('v',value),('mask in attention',attention_mask),('weights',r[1]),('attention out',r[0])])
    return r
Q.eager_attention_forward=ea
def enc(i):
    seen.clear(); on[0]=True
    with torch.inference_mode(), c.context():
        ids=torch.tensor([m.conditioner.global_tokens(batch[i])],device='cuda:1'); T.encode_prompt(m,ids)
    on[0]=False; return [(n,x) for n,x in seen]
refs={i:[(n,x.cpu().clone()) for n,x in enc(i)] for i in (0,2)}
wrong=0
for it in range(120):
    i=(0,2)[it%2]; got=enc(i); lines=[]
    for (n,x),(n2,y) in zip(got,refs[i]):
        assert n==n2; x=x.cpu()
        if not torch.equal(x,y):
            d=x!=y; lines.append((n,str(x.dtype),tuple(x.shape),int(d.sum()),d.numel()))
            if n in('mask','weights','mask in attention') and wrong<2:
                w=d.nonzero(); print('     ',n,'where',w[0].tolist(),w[-1].tolist(),'got',x[d][:4].tolist(),'expected',y[d][:4].tolist(),flush=True)
                torch.save((n,x,y),OUT+f'bad_{name}_{it}_{n.replace(" ","_")}.pt')
    if lines:
        wrong+=1
        if wrong<5: print(name,'it',it,'sample',i,'FIRST',lines[:4],'of',len(got),flush=True)
    del got
    c.run([batch[i]],pixels=px[i:i+1])
print(name,'wrong',wrong,'of 120')
