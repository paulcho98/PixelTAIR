"""The miniature random model of tests/pixeltair (tiny.py) for the reader tests.

tests/pixeltair has its own forward.py and checks.py, whose names the reader scripts use too: tiny.py is imported here
with that folder first on the path, and the two names are free again afterwards.
"""

import functools
import sys
import tempfile
from pathlib import Path

_FOLDER = Path(__file__).resolve().parents[2] / "pixeltair"
_saved = {name: sys.modules.pop(name) for name in ("forward", "checks") if name in sys.modules}
sys.path.insert(0, str(_FOLDER))
try:
    import tiny
    from forward import narrow_decoder
finally:
    sys.path.remove(str(_FOLDER))
    for _name in ("forward", "checks"):
        sys.modules.pop(_name, None)
    sys.modules.update(_saved)

import torch  # noqa: E402

torch.set_num_threads(4)


@functools.lru_cache(maxsize=1)
def checkpoint():
    """Folder of a miniature SenseNova checkpoint in bfloat16 (3 layers, width 64), with the real tokenizer."""
    return tiny.build(tempfile.mkdtemp(prefix="miniature_"))[0]


def reader():
    """A fresh reader-only model of the miniature checkpoint on the CPU (loading.Reader)."""
    import loading

    narrow_decoder()
    return loading.load_reader("cpu", checkpoint())
