"""Optional check of the tiny A7 training step using PyTorch autograd."""
import torch
import torch.nn.functional as F

from run import SAMPLES, compare, run

torch.set_num_threads(1)
example = (SAMPLES / "A7.in").read_text()
it = iter(example.split())
C, D, H, width, T = (int(next(it)) for _ in range(5))
rate = float(next(it))
params = []


def matrix(rows, cols):
    values = [[float(next(it)) for _ in range(cols)] for _ in range(rows)]
    p = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    params.append(p)
    return p


def bias(size):
    return matrix(1, size)[0]


emb, pos = matrix(C, D), matrix(T, D)
g1, b1 = bias(D), bias(D)
wq, bq = matrix(D, D), bias(D)
wk, bk = matrix(D, D), bias(D)
wv, bv = matrix(D, D), bias(D)
wo, bo = matrix(D, D), bias(D)
g2, b2 = bias(D), bias(D)
up, bu = matrix(D, width), bias(width)
down, bd = matrix(width, D), bias(D)
gf, bf = bias(D), bias(D)
head = matrix(D, C)

n = int(next(it))
seq = torch.tensor([[int(next(it)) - 1 for _ in range(T + 1)] for _ in range(n)])
x = emb[seq[:, :-1]] + pos
normalized = F.layer_norm(x, (D,), g1, b1)


def project(w, b):
    return (normalized @ w + b).view(n, T, H, D // H).transpose(1, 2)


q, k, v = project(wq, bq), project(wk, bk), project(wv, bv)
scores = q @ k.transpose(-2, -1) / (D // H) ** 0.5
future = torch.ones(T, T, dtype=torch.bool).triu(1)
attention = scores.masked_fill(future, -torch.inf).softmax(-1)
out = (attention @ v).transpose(1, 2).reshape(n, T, D)
r = x + (out @ wo + bo)
hidden = F.gelu(F.layer_norm(r, (D,), g2, b2) @ up + bu, approximate="tanh")
logits = F.layer_norm(r + (hidden @ down + bd), (D,), gf, bf) @ head
loss = F.cross_entropy(logits.flatten(0, 1), seq[:, 1:].reshape(-1))
loss.backward()

# A7 prints the first sample's attention before it updates the parameters.
result = list(map(float, run("A7", data=example).split()))
rows = H * T * T
compare("loss", result[:1], [loss.item()])
compare("attention", result[1:1+rows], attention[0].flatten().tolist())
updated = torch.cat([(p - rate * p.grad).flatten() for p in params]).tolist()
actual = result[1+rows:1+rows+len(updated)]
compare("updated weights", actual, updated)
error = max(abs(x-y) for x, y in zip(actual, updated))
print(f"A7 mean loss {loss.item():.6f}. Checked {H} attention maps and "
      f"{len(updated)} updated values in {len(params)} tensors.")
print(f"Max absolute difference from PyTorch after one SGD step: {error:.3g}")
