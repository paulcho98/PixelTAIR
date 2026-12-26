import sys, torch, json
F='/work/pixeltair_runs/frozen_r8'
sys.path[:0]=[F+'/tests/pixeltair',F]
import checks as C
from checks import *
from tiny import ITEMS
from scalesr.pipeline import ScaleSR
assert C.slr_module.__file__.startswith(F)
OUT='/work/pixeltair_runs/diagnosis/'
def load(dtype):
    pipe=ScaleSR.from_pretrained(F+'/weights/ScaleSR-LoRA/scalesr_v1.safetensors',device='cuda:0',base_model=F+'/weights/SenseNova-U1.5-8B-MoT',compile=False,text={'mode':'branch','prompt_device':'cuda:1'})
    m=pipe.model
    if dtype==torch.float32:
        m.prompt_cache=None
        m.to(dtype); torch.cuda.empty_cache()
        with torch.no_grad():
            m.prompt_cache=[(k.to('cuda:0'),v.to('cuda:0')) for k,v in encode_prompt(m,pipe.input_ids.to('cuda:1'))]
    c=Checks(m,pipe.input_ids,1e9); c.dtype=dtype
    return pipe,c
log=[]
def record(kind,orig):
    def f(a,e,t,name):
        v=orig(a,e,t,name); log.append((kind,name,v)); return v
    return f
C.close=record('vec',C.close); C.close_images=record('img',C.close_images)
