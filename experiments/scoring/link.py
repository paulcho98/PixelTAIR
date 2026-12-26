# does an encoding without a mask explain the reported number?
from common import *
import scalesr.models.text as T
name=sys.argv[1]; pipe,c=load(getattr(torch,name)); m=c.model; N=T.native; orig=N.create_block_causal_mask
good=lambda i: orig(i.cpu()).to(i.device)
def none(i): return torch.zeros(1,1,len(i),len(i),device=i.device)
px=fixed_pixels(512,512,3).to('cuda:0'); batch=[ITEMS,[],ITEMS[:1]]; c.configure(mode='global_seq',slot='user')
def cells(a,b):
    s=torch.nn.functional.avg_pool2d((a-b).square().float(),32).mean(-3); return (s/b.square().mean()).sqrt()
def seq(fs):
    it=iter(fs); N.create_block_causal_mask=lambda i: next(it)(i)
R={}
for i in (0,2):
    seq([good]); R[i,'good']=c.run([batch[i]],pixels=px[i:i+1])[0].cpu()
    seq([none]); R[i,'none']=c.run([batch[i]],pixels=px[i:i+1])[0].cpu()
seq([good,good]); G=c.run(batch,pixels=px).cpu(); seq([none,good]); B=c.run(batch,pixels=px).cpu()
for i in (0,2):
    print(name,'sample',i,'alone without mask, batch correct:',round(float(cells(G[i],R[i,'none']).max()),4))
x=cells(B[0],R[0,'good']); print(name,'sample 0 batch without mask, alone correct:',round(float(x.max()),4),'cell (row, column)',divmod(int(x.argmax()),16),'cells above 0.05:',int((x>.05).sum()),'of 256, median',round(float(x.median()),3))
y=cells(G[0],R[0,'none']); print(name,'sample 0 alone wrong: cell',divmod(int(y.argmax()),16),'above 0.05:',int((y>.05).sum()),'median',round(float(y.median()),3))
from PIL import Image
def im(t): return ((t.clamp(-1,1)+1)*127.5).byte().permute(1,2,0).numpy()
Image.fromarray(np.concatenate([im(px[0].cpu()),im(R[0,'good']),im(R[0,'none'])],1)).save(OUT+f'sample0_input_correct_nomask_{name}.png')
