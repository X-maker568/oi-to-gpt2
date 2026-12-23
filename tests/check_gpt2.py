"""Compare cached C++ generation with a full PyTorch forward pass at each step."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from run import ROOT, run, compare


def load_weights(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    data = np.memmap(path, dtype="u1", mode="c")
    weights = {}
    for name, info in header.items():
        if name == "__metadata__" or name.endswith(".attn.bias"):
            continue
        a, b = info["data_offsets"]
        values = data[8+size+a:8+size+b].view("<f4")
        weights[name] = torch.from_numpy(values.reshape(info["shape"]))
    return weights


@torch.no_grad()
def next_scores(ids, weights):
    # Recompute every position. No KV cache in this version.
    length = len(ids)
    future = torch.ones(length, length, dtype=torch.bool).triu(1)
    table = weights["wte.weight"]
    x = table[ids] + weights["wpe.weight"][:length]

    def linear(x, name):
        return x @ weights[name + ".weight"] + weights[name + ".bias"]

    def norm(x, name):
        return F.layer_norm(x, (768,), weights[name + ".weight"], weights[name + ".bias"])

    for i in range(12):
        layer = f"h.{i}."
        qkv = linear(norm(x, layer + "ln_1"), layer + "attn.c_attn")
        q, k, v = [a.reshape(length, 12, 64).transpose(0, 1) for a in qkv.chunk(3, dim=-1)]
        scores = q @ k.transpose(1, 2) / 8
        attention = scores.masked_fill(future, -torch.inf).softmax(-1)
        out = (attention @ v).transpose(0, 1).reshape(length, 768)
        x = x + linear(out, layer + "attn.c_proj")
        hidden = linear(norm(x, layer + "ln_2"), layer + "mlp.c_fc")
        x = x + linear(F.gelu(hidden, approximate="tanh"), layer + "mlp.c_proj")
    return table @ norm(x[-1], "ln_f")


def next_id(ids, weights):
    return int(next_scores(ids, weights).argmax())


def token_bytes():
    order = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    rest = [b for b in range(256) if b not in order]
    alphabet = {chr(b): b for b in order}
    alphabet.update({chr(256+i): b for i, b in enumerate(rest)})
    rules = (ROOT / "vocab.bpe").read_text(encoding="utf-8").splitlines()[1:]
    pieces = [bytes([b]) for b in order + rest]
    for pair in rules:
        pieces.append(bytes(alphabet[ch] for ch in pair.replace(" ", "")))
    return pieces


# The space before "wife" belongs to token 3656. Keep it when taking suffixes.
AUSTEN = [1026, 318, 257, 3872, 26208, 10810, 11, 326, 257, 2060, 582, 287, 7797,
          286, 257, 922, 15807, 1276, 307, 287, 765, 286, 257, 3656, 13]


def check_austen(path, weights, pieces):
    text = (ROOT / "examples/austen.txt").read_text(encoding="utf-8").rstrip("\n")
    if b"".join(pieces[i] for i in AUSTEN) != text.encode():
        raise AssertionError("Unexpected Austen prompt")
    demo = run("gpt2", str(path), "--demo", timeout=180)
    lines = demo.splitlines()
    word = AUSTEN[-2]
    for k in (4, 15, 23):
        scores = next_scores(AUSTEN[-2-k:-2], weights)
        best = pieces[int(scores.argmax())].decode().strip()
        rank = 1 + int((scores > scores[word]).sum())
        percent = 100 * float(scores.softmax(-1)[word])
        row = next(line.split() for line in lines if line.lstrip().startswith(str(k) + " "))
        if row[1] != best or int(row[2]) != rank:
            raise AssertionError(f"Wrong top choice or rank at {k} tokens")
        compare("wife", [float(row[3].rstrip("%"))], [percent], 0.01)
        print(f"{k} tokens, first choice {best}, wife ranked {rank} at {percent:.2f}%.")
    p = next_scores(AUSTEN[:-1], weights).softmax(-1)
    row = next(line.split() for line in lines if line.startswith("After wife"))
    compare("punctuation", [float(x[:-1]) for x in row if x.endswith("%")],
            [100*float(p[11]), 100*float(p[13])], 0.01)
    answers = [line[len("GPT-2  >"):] for line in lines if line.startswith("GPT-2  >")]
    if len(answers) != 2:
        raise AssertionError("Expected two continuations")
    for answer, ids, count in zip(answers, (AUSTEN[:-2], AUSTEN.copy()), (29, 20)):
        for _ in range(count):
            ids.append(next_id(ids, weights))
        expected = b"".join(pieces[i] for i in ids[-count:]).decode()
        if answer != expected:
            raise AssertionError(f"Expected {expected!r}, got {answer!r}")
    print("Both punctuation probabilities and both Austen continuations matched.")


def check_long(path, weights, pieces):
    # 125 lines of eight tokens and a 25-token sentence put me one over the limit.
    ids = [40, 765, 284, 1487, 262, 995, 13, 198] * 125 + AUSTEN
    prompt = b"".join(pieces[i] for i in ids).decode()
    first = next_id(ids[-1024:], weights)
    second = next_id(ids[-768:] + [first], weights)
    expected = (pieces[first] + pieces[second]).decode() + "\n"
    output, notices = run("gpt2", str(path), "--greedy", "--tokens", "2", "--prompt", prompt,
                          timeout=900, with_stderr=True)
    if "Skipped the first 1 " not in notices or "Keeping 768 previous tokens" not in notices:
        raise AssertionError(f"Expected one initial trim and one cache rebuild. Got {notices!r}")
    if output != expected:
        raise AssertionError(f"Across the window boundary got {output!r}, expected {expected!r}")
    print(f"1,025 input tokens. Both predictions matched across the cache rebuild: {output!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "model.safetensors")
    parser.add_argument("--long", action="store_true", help="also cross the 1,024-token boundary on CPU")
    args = parser.parse_args()
    path = args.model.resolve()
    torch.set_num_threads(3)
    weights = load_weights(path)
    pieces = token_bytes()
    # Fixed input ids keep this side independent of the C++ encoder.
    for prompt, ids in [
        ("I want to change the", [40, 765, 284, 1487, 262]),
        ("Once upon a time", [7454, 2402, 257, 640]),
        ("Hello, world!", [15496, 11, 995, 0]),
        ("The capital of France is", [464, 3139, 286, 4881, 318]),
    ]:
        if b"".join(pieces[i] for i in ids) != prompt.encode():
            raise AssertionError("Unexpected vocabulary")
        start = len(ids)
        for _ in range(12):
            ids.append(next_id(ids, weights))
        expected = b"".join(pieces[i] for i in ids[start:]).decode("utf-8")
        output = run("gpt2", str(path), "--greedy", "--tokens", "12", "--prompt", prompt)
        if output != expected + "\n":
            raise AssertionError(f"{prompt!r} gave {output!r}, expected {expected!r} plus a newline")
        print(f"{prompt!r} matched for 12 greedy steps.")
    check_austen(path, weights, pieces)
    if args.long:
        check_long(path, weights, pieces)
