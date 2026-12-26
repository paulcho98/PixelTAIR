from common import *
import scalesr.models.text as T, numpy as np
from PIL import Image
from scalesr.infer import prepare_input
name=sys.argv[1]; dtype=getattr(torch,name); N=T.native
orig=N.create_block_causal_mask
fixed=lambda index: orig(index.cpu()).to(index.device)
# 1. how the shipped code computes the base prompt with a prompt device, right after loading
pipe,c=load(dtype); m=c.model; asloaded=[(k.cpu(),v.cpu()) for k,v in m.prompt_cache]
N.create_block_causal_mask=fixed
with torch.no_grad(), c.context(): good=T.encode_prompt(m,c.ids.to('cuda:1'))
good=[(k.cpu(),v.cpu()) for k,v in good]
same=all(torch.equal(a,b) for p,q in zip(asloaded,good) for a,b in zip(p,q))
print(name,'base prompt as loaded equals correct mask:',same,flush=True)
px=fixed_pixels(512,512,3).to('cuda:0')
wrongbase={}
for label,mk in (('shipped',orig),('mask built on the CPU',fixed)):
    N.create_block_causal_mask=mk; bad=0
    for it in range(40):
        c.run(None,pixels=px[:1])
        with torch.no_grad(), c.context(): g=T.encode_prompt(m,c.ids.to('cuda:1'))
        bad+=not all(torch.equal(a.cpu(),b) for p,q in zip(g,good) for a,b in zip(p,q))
    print(name,label,': base prompt encoded after an image, wrong',bad,'of 40',flush=True)
N.create_block_causal_mask=fixed
m.prompt_cache=[(k.to('cuda:0'),v.to('cuda:0')) for k,v in good]
# 2. noise floors of keys and values
def rel(p,q): 
    return torch.stack([((a.float()-b.float()).norm(dim=-1)/b.float().norm(dim=-1)).flatten().max().cpu() for x,y in zip(p,q) for a,b in zip(x,y)])
def allrel(p,q): return torch.cat([((a.float()-b.float()).norm(dim=-1)/b.float().norm(dim=-1)).flatten().cpu() for x,y in zip(p,q) for a,b in zip(x,y)])
def show(label,p,q):
    e=allrel(p,q); r=rel(p,q); l=int(r.argmax())
    print(f"{name} FLOOR {label}: median {e.median():.2e} p99 {e.quantile(.99) if e.numel()<16e6 else np.quantile(e.numpy(),.99):.2e} max {e.max():.2e} (layer {l//2} {'kv'[l%2]}); max by layer {[round(float(r[2*i:2*i+2].max()),4) for i in (0,1,5,10,20,30,41)]}",flush=True)
c.configure(); tk=[m.conditioner.instance_tokens(i) for i in ITEMS]; att=m.conditioner.attach
with torch.inference_mode(), c.context():
    P0=m.conditioner.base_ids; enc=lambda ids: T.encode_prompt(m,torch.tensor([ids],device='cuda:1'))
    cut=lambda l,s,n: [(k[s:s+1,:,:n],v[s:s+1,:,:n]) for k,v in l]
    a=enc(P0); show('released prompt, same call twice',enc(P0),a)
    show('released prompt, plus 8 later tokens (causal: no effect)',cut(enc(P0+tk[1]+tk[0]),0,len(P0)),a)
    two=lambda ids,n: T.encode_prompt(m,torch.tensor([ids]*n,device='cuda:1'))
    show('released prompt, batch of 2 equal copies',cut(two(P0,2),0,len(P0)),a)
    eb=lambda ids: T.encode_branches(m,m.prompt_cache,att,ids)
    for i in (0,1):
        al=eb([tk[i]]); n=len(tk[i])
        show(f'instance {i}, same call twice',eb([tk[i]]),al)
        show(f'instance {i}, 3 equal copies vs 1',cut(eb([tk[i]]*3),0,n),al); show(f'instance {i}, copy 2 vs copy 0',cut(eb([tk[i]]*3),2,n),cut(eb([tk[i]]*3),0,n))
        show(f'instance {i}, 5 padding tokens',cut(eb([tk[i]+[0]*5]),0,n),al)
# 3. the checks again, with the correct mask
for mode in ('inference','training'):
    with c.use(mode):
        log.clear(); c.batch_invariance(); print(name,mode,'fixed_pixels batch_invariance',[(n[:60],round(v,6)) for k,n,v in log],flush=True)
        worst=max(max(v for _,_,v in (log.clear(),c.batch_invariance(),log)[2]) for _ in range(5)); print(name,mode,'5 more repeats: max',worst,flush=True)
# 4. real images
rows=[json.loads(l) for l in open('/work/pixeltair_runs/manifests/satext_test_lv2.jsonl')]
rows=[r for r in rows if len(r['instances'])>=2][:8]
X=torch.cat([prepare_input(Image.open(r['lq']).convert('RGB'),'cuda:0')[0] for r in rows]); I=[r['instances'] for r in rows]
def cell(a,b):
    s=torch.nn.functional.avg_pool2d((a-b).square().float(),32).mean(-3); return (s/b.float().square().mean((-3,-2,-1),keepdim=True)[...,0]).sqrt()
save={'ids':[r['id'] for r in rows]}
for mode in ('inference','training'):
    with c.use(mode):
        for tn,t in (('global_seq',dict(mode='global_seq',slot='user')),('bind',dict(visibility='bind')),('no text',None)):
            if t: c.configure(**t)
            f=lambda s: c.run([I[i] for i in s] if t else None,pixels=X[list(s)]).cpu()
            alone=torch.cat([f([i]) for i in range(8)]); save[mode,tn]=alone
            pairs=torch.cat([f([i,i+1]) for i in range(0,8,2)]); quad=torch.cat([f([0,1,2,3]),f([4,5,6,7])]); cop=torch.cat([f([i,i])[:1] for i in range(8)])
            for ln,o in (('pairs',pairs),('batches of 4',quad),('2 equal copies',cop)):
                e=cell(o,alone).flatten(); print(f'{name} REAL {mode} {tn} {ln}: median {e.median():.2e} p99 {e.quantile(.99):.2e} max {e.max():.2e} | RMS in 8-bit levels {float((o-alone).square().mean().sqrt()*127.5):.3f}',flush=True)
for tn in ('global_seq','bind','no text'): print(name,tn,'modes bitwise equal',torch.equal(save['inference',tn],save['training',tn]))
e=cell(save['inference','bind'],save['inference','no text']); print(name,'effect of bind text itself: median',float(e.median()),'max',float(e.max()))
torch.save(save,OUT+f'real_{name}.pt')
