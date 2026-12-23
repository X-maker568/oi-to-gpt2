# Getting from a score to a prediction

[Previous · Six weights](backprop.md) · [All 12 photos](README.md) · [Next · Attention](attention.md)

## Multiplying four probabilities

<p align="center"><a href="pages/03-probabilities.jpg"><img src="pages/03-probabilities.jpg" width="435" alt="My softmax formula, the max trick and four next-token probabilities multiplied together."></a><br><sub>Photo 03 of 12 · <a href="pages/03-probabilities.jpg">Open full size</a></sub></p>

I had two questions here. How do I turn a row of scores into probabilities? And if the model gets four chances to predict the next token, how do I score the whole sequence?

For the first one, I used softmax. Exponentiate each score and divide by the sum. The note about `exp(1000)` is why I [subtract the biggest score first](../exercises/A3.cpp#L9-L16). That divides the top and bottom of the fraction by the same number, so the probabilities stay the same.

For the second one, the four probabilities on my page are `0.5`, `0.3`, `0.8` and `0.1`. At each step I give the model the correct prefix and ask how much probability it puts on the actual next token. Multiplying gives `0.012`. Imagine doing that for a thousand tokens. The product can get so small that the computer rounds it to zero.

## Differentiating the loss

<p align="center"><a href="pages/04-loss-gradient.jpg"><img src="pages/04-loss-gradient.jpg" width="435" alt="My cross-entropy derivation ends with a probability minus an indicator."></a><br><sub>Photo 04 of 12 · <a href="pages/04-loss-gradient.jpg">Open full size</a></sub></p>

Taking logs lets me add instead. The minus sign turns a high probability into a low loss. For the four numbers above, the total loss is `-ln(0.012) ≈ 4.423`. Per prediction that's about `1.106`.

At the bottom of the page I got the derivative down to one line in [A3](../exercises/A3.cpp#L17-L19).

```cpp
delta[x][i]+=p[i]-(i==y);
```

I can check the sign with the [A3 input](../exercises/samples/A3.in). Both scores start at zero. Each token gets probability `0.5` and the answer is token 2. In C++, `(i==y)` is 1 for the correct token and 0 for the other one.

| Token | Gradient | Score after subtracting 0.2 times the gradient |
| --- | --- | --- |
| 1 | `0.5 - 0 = 0.5` | `-0.1` |
| 2 | `0.5 - 1 = -0.5` | `0.1` |

Now the right token has the higher score. You can see that pair on the [second line of the output](../exercises/samples/A3.ans).

## Giving the model more context

<p align="center"><a href="pages/05-context.jpg"><img src="pages/05-context.jpg" width="685" alt="A4 on the left and A3 on the right, with a sketch of the embedding table, the MLP and the derivative of tanh."></a><br><sub>Photo 05 of 12 · <a href="pages/05-context.jpg">Open full size</a></sub></p>

Read the right page first. The red `1` next to A3 means I only get one token of context. On the left, A4 lets me look up several rows of the embedding table, put them end to end and [feed the result to a small network](../exercises/A4.cpp#L9-L23). That's the MLP in my sketch.

I wrote out the derivative of `tanh` underneath. I already have its output in `h`, so I just multiply by [`1 - h[i] * h[i]`](../exercises/A4.cpp#L48-L53) on the way back.

The [first training example](../exercises/samples/A4.in) uses token 1 twice. Both lookups used the same row, so [both gradients go back to it](../exercises/A4.cpp#L59-L64). If I used `=` instead of `+=`, the second one would wipe out the first.

## Finding the missing sum

<p align="center"><a href="pages/06-matrices.jpg"><img src="pages/06-matrices.jpg" width="435" alt="My A5 sketch of four arrows, a row times a column and the sum over a batch."></a><br><sub>Photo 06 of 12 · <a href="pages/06-matrices.jpg">Open full size</a></sub></p>

I drew four arrows into one circle. The same four multiplications fit into one row times one column. That's how I went from my loops in A1 to the [matrix multiplication in A5](../exercises/A5.cpp#L47-L56).

Going backwards, I thought there shouldn't be a sum. I left that comment [right above the line](../exercises/A5.cpp#L75-L78).

```cpp
gw[i]=mul(tr(delta[i]),rh[i-1]);
```

To see what the inner loop adds, go back to [A2](../exercises/samples/A2.in). The first weight starts at `1`. Its two inputs are `1` and `2`. The two output gradients are `-4` and `2`. That's one row times one column again.

```text
(-4) × 1 + 2 × 2 = 0
```

So the [first weight stays at 1](../exercises/samples/A2.ans). Each example wanted to move it. They just wanted to move it in opposite directions by the same amount.

[Next · Five words and a blank](attention.md) · [All 12 photos](README.md)
