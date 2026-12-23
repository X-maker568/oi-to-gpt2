# Read the same weights with NumPy so I can compare them with --check.
# python tools/check_weights.py model.safetensors
import json
import re
import struct
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "model.safetensors"
with open(path, "rb") as f:
    header_length = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(header_length))
metadata = header.pop("__metadata__", None)
data_start = 8 + header_length


def load(name):
    tensor = header[name]
    begin, end = tensor["data_offsets"]
    values = np.fromfile(path, dtype="<f4", count=(end - begin) // 4, offset=data_start + begin)
    return values.reshape(tensor["shape"])


def skipped(name):
    return re.fullmatch(r"h\.\d+\.attn\.(masked_)?bias", name) is not None or name == "lm_head.weight"


print(f"header length: {header_length} bytes, {len(header)} tensors, __metadata__ = {metadata}")
total = 0
for name, tensor in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
    print(f"{name:<28}{tensor['dtype']:<6}[{', '.join(str(d) for d in tensor['shape'])}]")
    if skipped(name):
        continue
    total += int(np.prod(tensor["shape"]))
print("skipped:", [name for name in sorted(header) if skipped(name)])
print("total parameters (without skipped):", total)


def show(label, values):
    print(label.ljust(29) + " " + " ".join(f"{v:.6f}" for v in values))


show("wte.weight[0][0..3]:", load("wte.weight")[0, 0:4])
show("wte.weight[50256][764..767]:", load("wte.weight")[50256, 764:768])
show("h.11.attn.c_attn.weight[767][2300..2303]:", load("h.11.attn.c_attn.weight")[767, 2300:2304])
show("ln_f.bias[0..3]:", load("ln_f.bias")[0:4])
