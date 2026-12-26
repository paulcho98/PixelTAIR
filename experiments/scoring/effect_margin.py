import torch
D = "/work/pixeltair_runs/diagnosis/"
def cell_errors(actual, expected):
    square = torch.nn.functional.avg_pool2d((actual - expected).square().float(), 32).mean(-3)
    return (square / expected.float().square().mean((-3, -2, -1))[..., None, None]).sqrt()
for name in ("bfloat16", "float32"):
    save = torch.load(D + f"real_{name}.pt")
    plain = save["inference", "no text"]
    print(name, "ids", save["ids"])
    for text in ("bind", "global_seq"):
        effect = cell_errors(save["inference", text], plain)
        top = effect.flatten(1).max(1).values
        eighth = effect.flatten(1).topk(8).values[:, -1]
        print(f"  {text:10} max cell effect per image:", [round(v, 3) for v in top.tolist()])
        print(f"  {text:10} 8th strongest cell      :", [round(v, 3) for v in eighth.tolist()])
