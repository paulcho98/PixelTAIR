import sys,torch
S=torch.load('/work/pixeltair_runs/diagnosis/reload_share.pt')
rms=lambda t:t.square().mean().sqrt().item()
p=lambda a,b:(a*b).double().mean().item()
for f in dict.fromkeys(k[0] for k in S):
    print('==',f.split('/')[-2:])
    E=lambda kind,dt,s,d:S[f,kind,dt][s,d,'text']-S[f,kind,dt][s,d,'plain']
    for s in range(4):
        t,r,i=(E(k,'float32',s,0) for k in('training','rounded','reloaded'))
        b=[[E(k,'bfloat16',s,d) for d in range(3)] for k in('training','rounded','reloaded')]
        old=[p(b[2][d],b[0][d])/p(b[0][d],b[0][d]) for d in range(3)]
        selfs=[p(b[0][1],b[0][0])/p(b[0][0],b[0][0]),p(b[0][2],b[0][1])/p(b[0][1],b[0][1])]
        rr=p(b[2][1],b[2][0])/p(b[2][0],b[2][0])
        new=[p(b[2][d],b[0][d])/p(b[1][d],b[0][d]) for d in range(3)]
        cross=[p(b[2][d],b[0][d])/p(b[0][(d+1)%3],b[0][d]) for d in range(3)]
        print(s,'f32 effect %.4f'%rms(t),'share reloaded %.4f rounded %.4f | bf16 effect %.4f noise %.4f'%(p(i,t)/p(t,t),p(r,t)/p(t,t),rms(b[0][0]),rms(b[0][0]-t)),'| old',[round(v,3) for v in old],'training vs itself',[round(v,3) for v in selfs],'reloaded vs itself',round(rr,3),'| /rounded',[round(v,3) for v in new],'/2nd draw',[round(v,3) for v in cross],'| bf16 reloaded onto f32 training',round(p(b[2][0],t)/p(t,t),3))
