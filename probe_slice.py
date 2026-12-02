import os
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

path = os.path.join(tempfile.mkdtemp(), "x.safetensors")
save_file({"w": torch.arange(24).reshape(4, 6)}, path)
sl = safe_open(path, framework="pt", device="cpu").get_slice("w")
cases = {
    "list only": lambda: sl[[2, 0]],
    "tuple list+slices": lambda: sl[([2, 0], slice(None))],
    "tuple list+slices nested": lambda: sl[([2, 0], slice(None, None, None))],
    "ellipsis rest": lambda: sl[([2, 0], ...)],
}
for label, call in cases.items():
    try:
        print(label, "->", call().tolist())
    except Exception as exc:
        print(label, "fails:", type(exc).__name__, exc)
