# oi-to-gpt2

**I built a C++ program that runs GPT-2 on my CPU.** Give it the beginning of a sentence and it can keep writing, one *token* at a time. A token can be a whole word, part of a word, or just a comma.

I wanted to understand how GPT works, so I broke it down into [seven coding challenges](exercises/README.md). I solved each one in C++, then put the pieces together to build my first inference engine. Studying one of those pieces led me to [FlowMoE](#what-i-built-next), my follow-up project on splitting the work across several computers.

## Why Jane Austen?

**My AP Literature teacher asked me to write a research paper on *Pride and Prejudice*. I decided to consult Jane Austen.**

It was the summer before my senior year of high school. I'd been teaching myself how language models work for fun. At first I wondered what an AI would make of the novel. Then I thought, *If I gave it everything Austen ever wrote, could I take my questions straight to the author?*

I used Austen's works, one at a time, to *fine-tune* a copy of GPT-2. That meant giving it more practice predicting what came next in her prose. I loaded that version into my engine and typed in one of the questions from my paper.

And it actually answered me. I'd written the [loop](generation.h#L109-L119) that put those words on the screen, but watching the reply come in felt like I'd summoned Jane Austen for office hours, two centuries late.

## Could GPT-2 finish the first sentence?

What could GPT-2 do before my extra training? For the [demo you can run here](#run-gpt-2), I loaded [the original GPT-2 small's weights](https://huggingface.co/openai-community/gpt2). I took the [opening line](examples/austen.txt) of [*Pride and Prejudice*](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) and hid the last word and the full stop.

> It is a truth universally acknowledged, that a single man in possession of a good fortune must be in want of a \_\_\_\_

Here's what GPT-2 wrote next.

> wife, and that the best of men are not to be found in a state of love, but in a state of want of a wife.

**Jane Austen stopped at *wife*. My program put a comma after it.**

What I like about Austen's joke is that all we know about this man is that he's single and rich, and somehow we already know what he wants. GPT-2 spent another 27 tokens after the comma only to get back to *wife*.

Then I gave it the complete sentence, full stop included.

> But it is not so with the whole world. The whole world is in need of a wife.

Apparently one bachelor wasn't enough.

[Run GPT-2](#run-gpt-2) · [Replay both passages](examples/README.md) · [How I scored the words](main.cpp#L73-L82) · [Inside the model](inference.h#L84-L116) · [My handwritten notes](#my-notebook)

## How much of the sentence did it need?

When I gave GPT-2 just *in want of a*, its first guess was *good*. How much more of the line would it need before it guessed *wife*? I tried the last 4 tokens, the last 15 and all 23. The space before *wife* is part of the token.

| Tokens shown | First guess | Rank of *wife* | Probability of *wife* |
| ---: | --- | ---: | ---: |
| 4 | good | 58 | 0.20% |
| 15 | good | 2 | 6.92% |
| 23 | wife | 1 | 24.78% |

My program usually picks from the 40 most likely tokens. With just four tokens of context, *wife* wouldn't even make the list. To find its rank, I [counted every token that scored higher](main.cpp#L73-L82).

After *wife*, the comma got **29.30%** and the full stop got **18.67%**. Both runs pick the highest score at every step. I can't tell from one opening line whether GPT-2 saw it during training.

## What I built

My [loader](loader.cpp#L120-L144) reads [124,439,808 parameters](docs/checks.md#checks-with-gpt-2-small) from [OpenAI's pretrained GPT-2 small](https://huggingface.co/openai-community/gpt2). I wrote the [matrix multiplication](math_ops.cpp#L1-L13) as three loops. Inference runs offline without a GPU or an ML framework.

### Following the comma through my code

1. [My tokenizer](tokenizer.h#L120-L143) turns the opening sentence into 25 IDs. The last two are `3656` for ` wife` and `13` for the full stop. I leave both out of the first prompt.
2. I call [`GPT2::push`](inference.h#L84-L107) once for each of the 23 remaining IDs. Each starts as 768 numbers. In each of 12 blocks, [12 attention heads](inference.h#L43-L70) read the current and earlier positions. The [MLP](inference.h#L71-L75) expands the row to 3,072 numbers and brings it back to 768.
3. [`logits()`](inference.h#L109-L116) scores all 50,257 possible next tokens with the input embedding table. ID `3656` wins. I feed it back in. This time ID `11` wins. That's the comma.

Here's the [loop](generation.h#L109-L119) that printed both passages.

```cpp
for(int i=0;i<n;i++){
	int id=sample(scores(),greedy,random_engine);
	if(id==Tokenizer::EOS){
		ended=true;
		break;
	}
	output.append(tokenizer.decode(id));
	feed(id);//the next call to scores() will process it, even after /more
}
```

The first 23 tokens can't see *wife* yet. Their keys and values stay the same, so I [save them in each layer](inference.h#L36-L51) and compute one new row.

GPT-2 small has 1,024 positions. I can't just move cache row 256 to row 0. It still contains information about position 256. When the window fills up I [keep the last 768 IDs](generation.h#L42-L56), add the new token and [rebuild the cache](generation.h#L96-L108) from position 0. That's why there's a pause on long passages.

## The seven problems I started with

I turned each step into the kind of problem I knew from Olympiad in Informatics (OI) practice, with sample input and an answer I could check. In [A1](exercises/A1.cpp) I could draw every weight on one page. In [A2](exercises/A2.cpp) the first weight in the [sample](exercises/samples/A2.in) starts at `1` and the [answer](exercises/samples/A2.ans) still says `1.000000`. One example contributes `-4` to its gradient and the other contributes `+4`.

[A3](exercises/A3.cpp) predicts the next token from just the last one. Try telling *river bank* from *savings bank* if all you see is *bank*. In [A4](exercises/A4.cpp) I gave the model several tokens. In [A5](exercises/A5.cpp#L75-L78) I rewrote the training loops with matrices.

```cpp
gw[i]=mul(tr(delta[i]),rh[i-1]);
```

I left a question in the code here. I thought the gradient of a weight was one multiplication. Where did the sum come from? That multiplication gives me one example's contribution. The matrix product adds them up. I'd already done it with the `-4` and `+4` in A2.

In [A6](exercises/A6.cpp) I worked out the backward pass for one attention head. You can [try the two-token case by hand](exercises/README.md#two-tokens-by-hand). In [A7](exercises/A7.cpp) I trained a small Transformer block for one step.

Here are the [attention weights](exercises/samples/A7.ans) before that step. The input is `1 2 1`. Each row shows where one position looks. A dash marks a future position it can't see.

![Two attention heads on the A7 sample. In the last row of head 2, the first and third positions get 44.2% and 32.0%.](docs/attention.png)

The first and third tokens are both `1`. Why does the last row of head 2 give them **44.2%** and **32.0%**? I add a different vector at each position. When I [set those vectors to zero](tests/run.py#L92-L102), the two copies have identical keys. Both get **37.6%**.

## Run GPT-2

From the repository root, use 64-bit GCC with libstdc++ and Python 3. The [download script](tools/get_model.py) verifies the 548 MB checkpoint and reuses an existing copy.

```sh
g++ -std=c++11 -O2 main.cpp -o gpt2
./gpt2 --self-test
python3 tools/get_model.py
./gpt2 --demo
```

The demo generates 29 tokens from the unfinished sentence and 20 from the complete one. I also tried letting the second run go on for 128. It repeated “The whole world is in need of a man.” ten times. Try the same input with and without `--greedy`.

```sh
./gpt2 --prompt-file examples/austen.txt --tokens 128 --greedy
./gpt2 --prompt-file examples/austen.txt --tokens 128
```

For another book, pass the path to your own UTF-8 file. For one line, use `--prompt "I want to change the"`. Both commands print just the new text.

On Windows I use `python` and `.\gpt2.exe`. With the weights in place I can open `main.cpp` alone or [gpt2.dev](gpt2.dev) in Red Panda C++ and press **F11**. The program shows the second run and waits for input. Type `/demo` for both runs.

For interactive mode, run `./gpt2`. Type one line or use `/paste` and finish with `/end` on its own line. **`/more` keeps writing.** A new prompt starts over. Try `/tokens 256`, `/greedy`, `/sample` or `/exit`.

By default I sample up to **128 new tokens** per turn from the top 40 at temperature 0.8. The limit is adjustable from 1 to 1,024. A longer prompt starts with its last 1,024 tokens. The program reports when it drops earlier text.

## How I checked the output

In a contest I can compare my answer to the sample. Here, a comma is a perfectly plausible answer even if it isn't what Austen wrote.

I ran the same weights through a [PyTorch version](tests/check_gpt2.py#L30-L57) that recomputes every position at each step. [All three ranks and both passages matched](tests/check_gpt2.py#L77-L107). The five probabilities agreed within 0.01 percentage points. On a [1,025-token prompt](tests/check_gpt2.py#L110-L123), the predictions on both sides of the cache rebuild matched too.

`make -j2 test` checks all eight solutions. I wrote A2 twice, once with [arrays](exercises/A2.cpp) and once with [vectors](exercises/A2_vector.cpp). I also checked [18 derivatives in A6](tests/run.py#L55-L89) by finite differences and [197 updated numbers in A7](tests/check_a7.py) against PyTorch. The [test guide](docs/checks.md) has the commands and results.

## My notebook

On the first page I drew six weights. On page 11 I wrote a loop with six steps in red beside it. Click a page to see where the calculation ended up in my code. There are English walkthroughs for [all 12 photos](studynotes/README.md).

| [01 · Six weights](studynotes/backprop.md#a-network-with-six-weights) | [08 · Five tokens](studynotes/attention.md#five-tokens-and-one-query) | [11 · Twelve layers](studynotes/gpt2.md#the-loop-in-the-margin) |
| :---: | :---: | :---: |
| [![The six weights I used in my first test.](studynotes/pages/01-forward-pass.jpg)](studynotes/backprop.md#a-network-with-six-weights) | [![My sketch of the matrix shapes for a five-token prompt.](studynotes/pages/08-five-tokens.jpg)](studynotes/attention.md#five-tokens-and-one-query) | [![The six operations I wrote in red next to my loop.](studynotes/pages/11-block-loop.jpg)](studynotes/gpt2.md#the-loop-in-the-margin) |
| [Update a weight](exercises/A1.cpp#L20-L47) | [Compute attention](inference.h#L43-L69) | [Run all 12 blocks](inference.h#L93-L103) |

My first test still uses the numbers on page 1. I got `(1 - 0.4)² = 0.36` on paper. When I [ran the diagram through A1](studynotes/backprop.md#run-it), it printed `0.36` and changed the weight I labelled `w5` from `1` to `1.012`.

## What I built next

Studying GPT-2's feed-forward layers, also called MLPs, led me to build **FlowMoE**, a mixture-of-experts (MoE) model with a network flow scheduler. I split part of each layer into smaller networks called experts. When two computers have a copy of the same expert, which one should get the next job? A faster computer might already have six jobs waiting. The slower one might be free.

---

I wrote the solutions and most of the inference code by hand. I used AI to help design the problems, work through the math, debug, add the longer generation mode and prepare the tests and documentation.

[MIT license](LICENSE) · [Files and sources](third_party/README.md)
