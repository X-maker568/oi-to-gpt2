# My GPT-2 notebook

[Back to the project](../README.md) · [Run my first calculation](backprop.md#run-it) · [All seven C++ problems](../exercises/README.md)

I switch between Chinese, English and C++ on the same page. Each photo comes with an English walkthrough. Pick a page below to follow it into the code. Click the photo in the walkthrough to zoom in.

To see how the [inference engine](../inference.h#L84-L116) works, start at [the loop on page 11](gpt2.md#the-loop-in-the-margin). Compare the six steps in red with the [body of the C++ loop](../inference.h#L94-L103). To follow my first calculation, start with **01** and **02**. The network I drew has six weights. After one training step, three of them stay exactly where they were. You can see why just by looking at the lower of the two middle circles.

| [01 · Why 0.36?](backprop.md#a-network-with-six-weights) | [02 · Where did 1.012 come from?](backprop.md#updating-the-six-weights) | [03 · Four probabilities](prediction.md#multiplying-four-probabilities) |
| :---: | :---: | :---: |
| [![Two inputs feed two hidden units and one output. I drew the weights on the arrows and the loss in the corner.](pages/01-forward-pass.jpg)](backprop.md#a-network-with-six-weights) | [![Chain rule calculations for the first layer and the handwritten updates for all six weights.](pages/02-weight-update.jpg)](backprop.md#updating-the-six-weights) | [![My softmax formula, the max trick and four next-token probabilities multiplied together.](pages/03-probabilities.jpg)](prediction.md#multiplying-four-probabilities) |
| **[04 · One line in A3](prediction.md#differentiating-the-loss)** | **[05 · One token or several?](prediction.md#giving-the-model-more-context)** | **[06 · The sum I missed](prediction.md#finding-the-missing-sum)** |
| [![My cross-entropy derivation ends with a probability minus an indicator.](pages/04-loss-gradient.jpg)](prediction.md#differentiating-the-loss) | [![A4 on the left and A3 on the right, with a sketch of the embedding table, the MLP and the derivative of tanh.](pages/05-context.jpg)](prediction.md#giving-the-model-more-context) | [![My A5 sketch of four arrows, a row times a column and the sum over a batch.](pages/06-matrices.jpg)](prediction.md#finding-the-missing-sum) |
| **[07 · Can it see the answer?](attention.md#hiding-the-next-token)** | **[08 · Five words, one blank](attention.md#five-tokens-and-one-query)** | **[09 · Twelve heads](attention.md#joining-twelve-heads)** |
| [![Training, prefill and decoding on one page, with a note about the KV cache.](pages/07-causal-mask.jpg)](attention.md#hiding-the-next-token) | [![A five-row input and the shapes of queries, keys and values for a single attention head.](pages/08-five-tokens.jpg)](attention.md#five-tokens-and-one-query) | [![Five attention weights, a weighted sum of values and twelve heads joined into one row.](pages/09-twelve-heads.jpg)](attention.md#joining-twelve-heads) |
| **[10 · Why mix the heads?](gpt2.md#mixing-the-heads)** | **[11 · My loop in the margin](gpt2.md#the-loop-in-the-margin)** | **[12 · The whole model](gpt2.md#the-whole-model)** |
| [![My questions about the output projection, the residual connection and normalization.](pages/10-residuals.jpg)](gpt2.md#mixing-the-heads) | [![My handwritten pseudocode for twelve blocks and six steps in red next to the loop.](pages/11-block-loop.jpg)](gpt2.md#the-loop-in-the-margin) | [![My table of shapes from five token IDs through twelve blocks to one predicted ID.](pages/12-whole-process.jpg)](gpt2.md#the-whole-model) |

## Three things to try

- [Change one bias](backprop.md#change-one-number) and see the other half of the network start learning.
- [Follow the fifth word](attention.md#five-tokens-and-one-query) in `I want to change the world` to five attention scores.
- [Compare the red list with my C++ loop](gpt2.md#the-loop-in-the-margin). My drawing has five rows. The program uses one at a time.
