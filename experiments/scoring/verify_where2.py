import sys, torch
case = sys.argv[1]
def build(index):
    L = index.size(0)
    i = index.unsqueeze(1).expand(L, L); j = index.unsqueeze(0).expand(L, L)
    ar = torch.arange(L, device=index.device)
    mask = (j == i) | (ar.unsqueeze(0) <= ar.unsqueeze(1))
    return torch.where(mask[None, None] > 0, torch.tensor(0.0), torch.tensor(float("-inf")))
ref = build(torch.arange(374))
wrong = errors = 0
for _ in range(100):
    try:
        if case == "current":
            out = build(torch.arange(374, device="cuda:0"))
        elif case == "other":
            out = build(torch.arange(374, device="cuda:1"))
        elif case == "other_set_current":
            with torch.cuda.device(1):
                out = build(torch.arange(374, device="cuda:1"))
        elif case == "cpu_then_move":
            out = build(torch.arange(374)).to("cuda:1")
        wrong += int(not torch.equal(out.cpu(), ref))
    except Exception as e:
        errors += 1
        if errors == 1: print("   first error:", type(e).__name__, str(e)[:90])
        break
print(f"{case}: torch {torch.__version__}; wrong {wrong}/100; stopped by error: {bool(errors)}")
