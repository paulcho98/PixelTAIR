from common import *
import collections, time
name=sys.argv[1]; dtype=getattr(torch,name)
pipe,c=load(dtype); m=c.model
print('loaded',name,[torch.cuda.memory_allocated(i)>>20 for i in (0,1)],flush=True)
res={}
for mode in ('inference','training'):
    with c.use(mode):
        for chk in ('all_visible','explicit_attention','independent_instances','causal_reference','position','batch_invariance','global_reference','binding','regions'):
            log.clear()
            try: r=getattr(c,chk)()
            except Exception as e: r=repr(e)[:200]
            g=collections.defaultdict(list)
            for k,n,v in log: g[n].append(v)
            res[mode,chk]=dict(g)
            print(mode,chk,'->',r,{k:f"{max(v):.3g}" for k,v in g.items()},flush=True)
# images
px=fixed_pixels(512,512,3).to('cuda:0'); batch=[ITEMS,[],ITEMS[:1]]; imgs={}
for mode in ('inference','training'):
    with c.use(mode):
        for tn,t in (('global',dict(mode='global_seq',slot='user')),('bind',dict(visibility='bind'))):
            c.configure(**t)
            for rep in (0,1):
                imgs[mode,tn,'batch',rep]=c.run(batch,pixels=px).cpu()
                imgs[mode,tn,'alone',rep]=torch.cat([c.run([it],pixels=px[i:i+1]) for i,it in enumerate(batch)]).cpu()
            for i,it in enumerate(batch): imgs[mode,tn,'copies',i]=c.run([it]*3,pixels=px[i:i+1].expand(3,-1,-1,-1)).cpu()
        imgs[mode,'plain','batch',0]=c.run(None,pixels=px).cpu()
        imgs[mode,'plain','alone',0]=torch.cat([c.run(None,pixels=px[i:i+1]) for i in range(3)]).cpu()
torch.save({'imgs':imgs,'res':res},OUT+f'measure_{name}.pt')
print('done')
