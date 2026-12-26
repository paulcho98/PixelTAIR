"""Which bfloat16 check rejects which loss of the text, on the miniature. Arguments: tree, run mode."""
import contextlib, itertools, sys
sys.path[:0] = [sys.argv[1] + "/tests/pixeltair", sys.argv[1]]
import test_prompt_device as T
c, run_mode = T.native_checks(), sys.argv[2]
checks = {n: getattr(c, n) for n in ("batch_invariance", "finite", "global_reference", "encodings", "explicit_attention", "regions")}
checks["real images"] = lambda: T.real_pairs(c)
off = {"watched": lambda *a: contextlib.nullcontext()}
with c.use(run_mode), T.working_limits(c):
    for kind, mode, (loss, when) in itertools.product(("plain", "hidden", "zeros"), ("branch", "global_seq"), T.LOSSES.items()):
        found = {}
        for watch in (True, False):
            names = []
            with contextlib.nullcontext() if watch else T.patched(c, "watched", off["watched"]), T.lost_text(c, kind, mode, when, run_mode == "training"):
                for n, check in checks.items():
                    try: check()
                    except AssertionError: names.append(n)
                    except Exception as e: names.append(f"{n}!{type(e).__name__}")
            found[watch] = ", ".join(names) or "NOTHING"
        print(f"{run_mode} | {kind} | {mode} | {loss} | {found[True]} | unwatched: {found[False]}", flush=True)
