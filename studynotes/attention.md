# Five words and a blank

[Previous · Next-token prediction](prediction.md) · [All 12 photos](README.md) · [Next · A whole GPT-2 block](gpt2.md)

## Hiding the next token

<p align="center"><a href="pages/07-causal-mask.jpg"><img src="pages/07-causal-mask.jpg" width="435" alt="Training, prefill and decoding on one page, with a note about the KV cache."></a><br><sub>Photo 07 of 12 · <a href="pages/07-causal-mask.jpg">Open full size</a></sub></p>

For the walkthrough I kept the five rows from my sketch and used a different sentence for my [five-token test](gpt2.md#one-more-check), `I want to change the world`. Cover the last word with your thumb. You can read five words and you're trying to predict the sixth. That gives me the five rows I drew on the next page.

During training the whole sentence is already in memory. How do I keep the model from reading the answer? In [A6](../exercises/A6.cpp#L55-L69) I stop the inner loop at `j <= i`. Position 5 can use the first five positions, including itself. It can't use position 6. That's the causal mask.

During generation I [feed the prompt in one token at a time](../generation.h#L96-L100). Each layer saves the keys and values it has already computed. When a new token comes in, [the loop over saved rows](../inference.h#L47-L67) ends at the current position. There's no future row to read.

Try [two tokens with equal attention scores](../exercises/README.md#two-tokens-by-hand). The first output is `1`. The second is `(1 + 3) / 2 = 2`. If the first output were also `2`, I'd know my loop had gone one step too far.

## Five tokens and one query

<p align="center"><a href="pages/08-five-tokens.jpg"><img src="pages/08-five-tokens.jpg" width="435" alt="Five words underlined separately, followed by the query, key and value shapes for one head."></a></p>

I ran the sentence through [my tokenizer](../tokenizer.h#L120). The dots below stand for spaces. Each space belongs to the token after it.

| Position | Piece | Token ID |
| ---: | --- | ---: |
| 1 | `I` | 40 |
| 2 | `·want` | 765 |
| 3 | `·to` | 284 |
| 4 | `·change` | 1487 |
| 5 | `·the` | 262 |
| 6 (covered) | `·world` | 995 |

I leave out `world`. The last token I give the model is `the`. There are five rows of 768 numbers. In one head I use 64 numbers as a query for the last token and 64 as a key for each token. Multiplying the query by the transposed keys gives

```text
(1 × 64) × (64 × 5) = (1 × 5)
```

Five scores, one per position. I divide each by `sqrt(64) = 8` and apply [softmax](../math_ops.cpp#L25-L43). The C++ code [computes the three projections together](../inference.h#L43-L60) and picks out 64 columns at a time.

## Joining twelve heads

<p align="center"><a href="pages/09-twelve-heads.jpg"><img src="pages/09-twelve-heads.jpg" width="435" alt="Five attention weights, a weighted sum of values and twelve heads joined into one row."></a><br><sub>Photo 09 of 12 · <a href="pages/09-twelve-heads.jpg">Open full size</a></sub></p>

These five weights are an example I worked out on paper. They add up to 1. For any one column of the value vectors, the output in that column is

```text
0.1 × V1 + 0.4 × V2 + 0.1 × V3 + 0.3 × V4 + 0.1 × V5
```

That gives one number. Doing it for all 64 columns gives the output of one head. Putting twelve of those rows side by side gives `12 × 64 = 768` numbers. The [inner loop](../inference.h#L62-L69) writes each head into its own part of the same row.

One thing I had to remember in the [backward pass](../exercises/A6.cpp#L82-L89) is that the first token can contribute to all five outputs. I need to collect its share from every one of them.

```cpp
dV(j,c)+=A(i,j)*dO(i,c);
```

Here's what the two heads of [my small A7 model](../exercises/A7.cpp#L110-L134) did with `1 2 1`. These are the weights before the update. The last row in each triangle does the same job as the five weights I used above.

![Two measured attention maps for the three-token A7 example. Each row can see only its own position and earlier ones.](../docs/attention.png)

[Next · Why do I need another matrix after attention?](gpt2.md) · [All 12 photos](README.md)
