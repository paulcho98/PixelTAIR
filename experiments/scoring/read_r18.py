import json,glob,os
R='/work/pixeltair_runs/'
for f in sorted(glob.glob(R+'smoke_r18/*/metrics.jsonl')):
    n=f.split('/')[-2]; rows=[json.loads(l) for l in open(f)]
    t=[r for r in rows if 'speed/seconds_per_step' in r and r['step']>1]; v=[r for r in rows if 'validation/seconds' in r]
    print(n,'steps',[r['step'] for r in rows if 'speed/seconds_per_step' in r],'s/step %.2f images/s %.2f'%(sum(r['speed/seconds_per_step'] for r in t)/len(t),sum(r['speed/images_per_second'] for r in t)/len(t)) if t else '',{k:round(max(r[k] for r in t),1) for k in t[0] if k.startswith('memory')} if t else '','validation s',[(r['step'],round(r['validation/seconds'],1)) for r in v],{k[18:]:round(max(r[k] for r in v),1) for k in (v[0] if v else {}) if 'validation/memory' in k})
for f in sorted(glob.glob(R+'logs/smoke_r18_*_memory.log')):
    m=[list(map(int,l.split()[1:])) for l in open(f) if len(l.split())>1]; m=[r for r in m if len(r)==len(m[0])]
    log=f.replace('_memory',''); print(os.path.basename(log),'peak MiB',[max(c) for c in zip(*m)],open(log).read().strip().splitlines()[-1][:60])
