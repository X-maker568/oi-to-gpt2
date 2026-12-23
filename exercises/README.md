# Seven small problems on the way to GPT-2

Each solution has its own `main()`. Pick one, read its input from stdin and compare the numbers it prints with the sample answer. I wrote down the input formats here so you can try the problems with your own numbers.

For a quick start, try [my handwritten A1 example](../studynotes/backprop.md#run-it) or work through **A6** below. You can check the first three numbers with a pencil.

## Two tokens by hand

```sh
g++ -std=c++11 -O2 exercises/A6.cpp -o a6
./a6 < exercises/samples/A6.in
```

In PowerShell, use `Get-Content exercises/samples/A6.in | .\a6.exe` after compiling. To try everything, run `make -j2 test` from the repo root, or `mingw32-make -j2 test` with MinGW and Python on your Windows PATH.

The [sample](samples/A6.in) has two tokens, each with one number. Their inputs and targets are both `[1, 3]`. The three weights are `WQ = 0`, `WK = 1` and `WV = 1`.

1. Both queries are zero. Every visible attention score is zero.
2. The first token can see only itself. Its output is `1`.
3. The second token can see both values. Equal scores mean equal weights. Its output is `(1 + 3) / 2 = 2`.
4. The squared error is `(1 - 1)^2 + (2 - 3)^2 = 1`. The first three lines of [A6.ans](samples/A6.ans) are the two outputs and this loss.

So the output starts with `1, 2, 1`. The next number is `-6`, the gradient of `WQ`. Why isn't it zero? At the second position, the two scores change at rates 3 and 9 when I change `WQ`. The weight on the second value changes at `(9 - 3) / 4 = 1.5`. The output changes at `(3 - 1) * 1.5 = 3`. Multiply by `2 * (2 - 3)` and I get `-6`.

## Pick a problem

| Problem | Task | Input | Expected output |
| --- | --- | --- | --- |
| [A1](A1.cpp) | One example, one gradient step | [A1.in](samples/A1.in) | [A1.ans](samples/A1.ans) |
| [A2](A2.cpp) and [A2 with vectors](A2_vector.cpp) | Accumulate a batch, then update once | [A2.in](samples/A2.in) | [A2.ans](samples/A2.ans) |
| [A3](A3.cpp) | Predict the next token from one token | [A3.in](samples/A3.in) | [A3.ans](samples/A3.ans) |
| [A4](A4.cpp) | Learn a table of embeddings and a fixed window model | [A4.in](samples/A4.in) | [A4.ans](samples/A4.ans) |
| [A5](A5.cpp) | Turn the training loops into matrix operations | [A5.in](samples/A5.in) | [A5.ans](samples/A5.ans) |
| [A6](A6.cpp) | Differentiate one causal attention head | [A6.in](samples/A6.in) | [A6.ans](samples/A6.ans) |
| [A7](A7.cpp) | Train one Transformer block and sample tokens | [A7.in](samples/A7.in) | [A7.ans](samples/A7.ans) |

## Input and output

Whitespace separates the numbers. Matrices are read row by row. The programs assume valid contest inputs with positive dimensions and nonempty batches. Token IDs start at **1**, except in **A5**, where the input starts at **0**. The generation problems read fixed draws in `[0, 1)` so everyone can reproduce the same samples.

### A1 and A2

Read `L`, the widths of all `L` layers including the input, and the learning rate. Use `L >= 2`. For layers 2 through `L`, read one row per neuron, with its incoming weights followed by its bias. Hidden layers use ReLU. The last layer is linear.

- A1 reads one input vector and one target vector. Print the sum of squared errors, then each neuron's weight gradients and bias gradient, then the updated rows.
- A2 reads `n` and then `n` input/target pairs. Print the updated rows after one step on the average gradient. Try duplicating every example. The result should stay the same.

In the array versions, keep `L` and each width below 100. The second A2 solution sizes its vectors from the input.

### A3

Read `V learning_rate`, a `V x V` table of scores, `n` and `n` pairs of current and next token IDs. Then read `m start` and `m` draws. Print the mean cross-entropy before the step, the updated table, then `m` sampled IDs. Keep `V`, `n` and `m` below 505.

### A4

Read `V d k H learning_rate`. Concatenate `k` embeddings of width `d` and pass them through a tanh layer of width `H`. Read these arrays in order.

| Array | Shape on stdin |
| --- | --- |
| Embeddings | `V x d` |
| Hidden weights, then bias | `H x (k*d)`, then `H` |
| Output weights, then bias | `V x H`, then `V` |

Read `n`, then `n` rows of `k` context IDs and one target. Read `m`, an initial window of `k` IDs and `m` draws. Print the mean cross-entropy, updated arrays in input order and sampled IDs. Keep `V`, `d`, `k*d`, `H`, `n` and `m` below 500.

### A5

Read `V K D L`, then `L` widths (`L >= 2`) starting at `K*D` and ending at `V`. Read the learning rate, number of epochs and batch size. Read the `V x D` embedding matrix, then the same weight and bias layout as A1. Finally read `n` and `n` zero-based token IDs with `n > K`.

There are `n-K` overlapping windows. For each epoch, print the mean loss accumulated while training in order. Then print the final embeddings and parameter rows. In the sample there are three windows and the batch size is two. Watch what happens to `m` in the last batch.

### A6

Read `T d`, then `X` of shape `T x d`, three `d x d` matrices `WQ WK WV` and targets `Y` of shape `T x d`. Print the output `O`, the sum of squared errors, then `dWQ dWK dWV dX`. Each gradient has the same shape as the matrix it refers to.

### A7

Read `C D H dff T learning_rate`. Here `C` is the vocabulary size, `D` the embedding width, `H` the number of heads, `dff` the feed-forward width and `T` the context length. Require `D % H == 0`. Read the 21 parameter arrays in this order.

| Arrays | Shapes |
| --- | --- |
| Token embeddings, position embeddings | `C x D`, `T x D` |
| First layer norm scale and bias | two rows of length `D` |
| Query, key, value, output projections | for each, `D x D` then a bias row of length `D` |
| Second layer norm scale and bias | two rows of length `D` |
| MLP up, then down | `D x dff`, bias `dff`, `dff x D`, bias `D` |
| Final layer norm scale and bias | two rows of length `D` |
| Language model head | `D x C` |

Read `n`, followed by `n` sequences of `T+1` IDs each. Use the first `T` as inputs and the last `T` as targets. Print the mean cross-entropy and the first sequence's `H` attention matrices before updating. Then print the 21 arrays after one SGD step. Finally read `m l`, a nonempty prompt of `l` tokens and `m` draws. Print `m` new token IDs.

**Try changing the positions.** In a copy of [A7.in](samples/A7.in), replace the three rows in the second matrix with zeros. In head 2, the first and last entries of the last row both become `0.375683`. The first and third input IDs are both 1. With identical inputs at those two positions, their keys are identical, so the same query gives them the same score.

A7 recomputes the most recent window each time and has a separate output matrix. The [GPT-2 program](../inference.h) instead saves past keys and values per layer and reuses the token embedding matrix for output scores.
