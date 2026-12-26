import torch
def build(index):
    L = index.size(0)
    i = index.unsqueeze(1).expand(L, L); j = index.unsqueeze(0).expand(L, L)
    ar = torch.arange(L, device=index.device)
    mask = (j == i) | (ar.unsqueeze(0) <= ar.unsqueeze(1))
    return torch.where(mask[None, None] > 0, torch.tensor(0.0), torch.tensor(float("-inf")))
ref = build(torch.arange(374))
print("torch", torch.__version__, "current device", torch.cuda.current_device(), "devices", torch.cuda.device_count())
for name, dev, ctx in (("mask on current GPU (cuda:0)", "cuda:0", None), ("mask on other GPU (cuda:1), current is cuda:0", "cuda:1", None), ("mask on cuda:1 with cuda:1 set as current", "cuda:1", 1)):
    wrong = 0
    for _ in range(100):
        idx = torch.arange(374, device=dev)
        if ctx is None:
            out = build(idx)
        else:
            with torch.cuda.device(ctx):
                out = build(idx)
        wrong += int(not torch.equal(out.cpu(), ref))
    print(f"{name}: {wrong}/100 wrong; sample values {sorted(set(out.flatten()[:400].tolist()))[:4]}")
out = build(torch.arange(374).cpu()).to("cuda:1")
print("built on CPU then moved to cuda:1:", "correct" if torch.equal(out.cpu(), ref) else "WRONG")
