# From a margin note to twelve layers

[Previous · Five tokens](attention.md) · [All 12 photos](README.md) · [Run GPT-2](../README.md#run-gpt-2)

## Mixing the heads

<p align="center"><a href="pages/10-residuals.jpg"><img src="pages/10-residuals.jpg" width="435" alt="My questions about the output projection, the residual connection and normalization."></a><br><sub>Photo 10 of 12 · <a href="pages/10-residuals.jpg">Open full size</a></sub></p>

At the top I wrote, “Why do I still need `W_O`?” Twelve heads already give me 768 numbers. Another `768 × 768` matrix leaves me with exactly the same number of entries.

I drew the heads next to each other. Before this multiplication, entry 1 comes from the first head and entry 65 comes from the second. After it, a single entry can use information from both. That's what the [output projection](../inference.h#L63-L70) buys me. The different jobs I wrote down for individual heads were guesses about what they might learn.

Next I add the result to the row that went into attention. This is a residual connection. If the new result is all zeros, I still have the old row. That's why both sides of the addition have to be 768 numbers wide.

## The loop in the margin

<p align="center"><a href="pages/11-block-loop.jpg"><img src="pages/11-block-loop.jpg" width="435" alt="My handwritten pseudocode for twelve blocks and six steps in red next to the loop."></a><br><sub>Photo 11 of 12 · <a href="pages/11-block-loop.jpg">Open full size</a></sub></p>

I wrote `gamma` and `beta` at the top because I wanted to know why I'd normalize the numbers and then let the model change them again. [Layer normalization](../inference.h#L6-L23) computes a mean and variance across the 768 entries of one token. After normalization, each entry gets its own learned scale and offset. The example in my notes gives one entry a scale of `3` and another a scale of `0.1`.

The red list next to my loop tells me exactly where each operation goes. Here it is beside [the loop in `GPT2::push`](../inference.h#L93-L103).

| In the margin | In my code |
| --- | --- |
| 1 · Layer norm | Normalize the current row with `W.ln1`. |
| 2 · Multi-head attention | Read the keys and values up through this position. |
| 3 · Residual connection | Add `attention_result` back to `X`. |
| 4 · Layer norm | Normalize the updated row with `W.ln2`. |
| 5 · MLP | Expand 768 numbers to 3,072, apply GELU and project back to 768. |
| 6 · Residual connection | Add `mlp_result` back to `X`. |

I repeat the six steps twelve times. The loop stays the same. Each layer has its own weights.

## The whole model

<p align="center"><a href="pages/12-whole-process.jpg"><img src="pages/12-whole-process.jpg" width="435" alt="My table of shapes from five token IDs through twelve blocks to one predicted ID."></a><br><sub>Photo 12 of 12 · <a href="pages/12-whole-process.jpg">Open full size</a></sub></p>

I made this table so I could track the size of the output after every operation. For `I want to change the world`, I feed in the [first five tokens](attention.md#five-tokens-and-one-query) and leave the last one out.

| Step | On paper, with the whole prompt | In C++, with one new token |
| --- | --- | --- |
| Add token and position embeddings | `5 × 768` | `1 × 768` |
| Mix the attention heads | `5 × 768` | `1 × 768` |
| Expand inside the MLP and apply GELU | `5 × 3072` | `1 × 3072` |
| Project back and add the residual | `5 × 768` | `1 × 768` |
| Keep the last row after the final normalization | `1 × 768` | `1 × 768` |
| Score the vocabulary | `1 × 50257` | `1 × 50257` |

On paper I kept all five rows and took the last one at the end. In my [C++ version](../generation.h#L96-L100) I call `push` five times. After the fifth call, the most recent row is the one I want.

I already have 50,257 rows of 768 numbers in the token embedding table. [`logits()`](../inference.h#L109-L116) reuses them. The dot product with each row gives a score for one possible next token. With `--greedy`, [the biggest score wins](../generation.h#L13-L21).

## One more check

I wanted to see whether the model would actually pick the word I had in mind. From the repository root, [build the program and get the weights](../README.md#run-gpt-2), then try this. Leave off the space after `the`.

```sh
./gpt2 --prompt "I want to change the" --tokens 1 --greedy
```

I had *world* in mind. GPT-2 picked **way**. That's token 835. [The PyTorch version](../tests/check_gpt2.py) picked 835 as well when I gave it the five IDs from page 8. The model can finish the sentence differently from me even when both implementations agree.

<details>
<summary>Check the prediction in PyTorch</summary>

With NumPy, CPU PyTorch and the checkpoint installed, start Python at the repository root. I use the same [reference code](../tests/check_gpt2.py) as in the other comparisons. It recomputes all five rows together.

```python
import sys
from pathlib import Path

sys.path.insert(0, "tests")
from check_gpt2 import load_weights, next_id, token_bytes

ids = [40, 765, 284, 1487, 262]
pieces = token_bytes()
assert b"".join(pieces[i] for i in ids) == b"I want to change the"
answer = next_id(ids, load_weights(Path("model.safetensors")))
print(answer, pieces[answer])
```

My output was `835 b' way'`. The space before `way` is part of the token.

</details>

When I keep generating, the next call to [`push`](../inference.h#L84-L107) gets 835. Repeat that process for seven tokens in total and the [full continuation](../tests/run.py#L117-L121) is ` way we think about the world.`

[Back to the project](../README.md) · [All 12 photos](README.md)
