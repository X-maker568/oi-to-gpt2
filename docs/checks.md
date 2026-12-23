# Building and checking the code

## One file or four?

The single-file entry point is [main.cpp](../main.cpp). I use this when I open one file in Red Panda C++ and press F11. It pulls in the three implementations because the headers alone just declare the functions.

For a multi-file build, [the Makefile](../Makefile) and [gpt2.dev](../gpt2.dev) define `GPT2_SEPARATE_BUILD`. This stops `main.cpp` from including the same definitions twice. The equivalent direct command is

```sh
g++ -std=c++11 -O2 -DGPT2_SEPARATE_BUILD main.cpp math_ops.cpp loader.cpp test.cpp -o gpt2
```

If a build says `multiple definition`, check that flag. If it says `undefined reference`, check that all four source files were compiled with it. Each `.cpp` file under [exercises](../exercises/README.md) is a separate program.

Use a 64-bit little-endian machine with GCC and libstdc++. I use `bits/stdc++.h` in the C++ code. I checked the C++11 and C++20 single-file builds with MinGW-w64 GCC 15.2 on Windows. On Windows, the single-file F11 build produces `main.exe` and the project builds `gpt2.exe`.

## Tests without a model

Run from the repo root. `make test` uses Python 3 and the standard library. GNU Make puts its executables in `build/`.

```sh
make -j2 test
```

In Windows PowerShell with MinGW-w64 on PATH, use `mingw32-make -j2 test`. The test runner also works with `python tests/run.py` once the programs have been built.

| Test | What could go wrong? |
| --- | --- |
| `--self-test` | I check the math, byte-level tokenizer and which IDs survive a full context window. |
| [A1 through A7](../tests/run.py) | A change to a loop could break an earlier answer. Both A2 versions have to match the same file. A1 also runs the [six-weight example from my notes](../studynotes/backprop.md#run-it). |
| A6 central differences | The output could be correct even if a gradient is wrong. Perturbing one input or weight by `+1e-5` and `-1e-5` gives an independent estimate of that derivative. |
| A7 position test | Removing position embeddings should make repeated keys equal in the first attention layer. |

The [optional A7 check](../tests/check_a7.py) uses CPU PyTorch and double precision. Run `python3 tests/check_a7.py` after `make exercises` if you have PyTorch installed. It reads the same sample and reconstructs the forward pass with PyTorch operations. Autograd supplies the gradients. The comparison covers the mean loss, attention maps and one SGD update. It does not compare the sampling loop to PyTorch.

To redraw the two attention maps from [A7.ans](../exercises/samples/A7.ans), run `python3 tools/plot_attention.py` with Matplotlib installed.

## Checks with GPT-2 small

```sh
python3 tools/get_model.py
make -j2 test
python3 tests/run.py --model model.safetensors
```

`get_model.py` downloads only if the file is missing. To verify a file elsewhere without downloading, pass `--verify path/to/model.safetensors`. If a checksum differs, the script leaves the existing file alone.

If you keep the weights elsewhere, run `./build/gpt2 path/to/model.safetensors --prompt "I want to change the" --tokens 7 --greedy` from the repo root. The program looks for `vocab.bpe` beside the executable, beside the checkpoint, then in the working directory.

For details, run `./build/gpt2 --check` on its own. [loader.cpp](../loader.cpp) checks the header, byte offsets, shapes, data types, finite values and total parameter count. You can cross-check the final four lines independently using `python3 tools/check_weights.py model.safetensors` with NumPy installed.

| Part | Parameter count |
| --- | ---: |
| Token embeddings | 38,597,376 |
| Position embeddings | 786,432 |
| 12 Transformer blocks | 85,054,464 |
| Final layer norm | 1,536 |
| **Total** | **124,439,808** |

The output projection reuses the token embeddings. Counting it again would add 38,597,376 parameters.

The [end-to-end test](../tests/run.py#L105-L149) checks both Austen continuations. It runs the complete sentence through `--prompt-file` as well, so the demo has to agree with the normal prompt reader. I also check a UTF-8 file with a byte order mark, Windows line endings and a blank line against `--prompt` and `/paste`.

For `/more` I split a seven-token answer into three tokens and four. I also repeat `Once upon a time` with an unrelated prompt in between. [`reset()`](../inference.h#L82-L86) puts the position back at zero. Later cache rows stay in memory, but attention never reads past the current position.

The automated GitHub workflow runs the smaller offline tests. The following comparisons need a local checkpoint.

## Does the cache change the output?

For an independent check, run `python3 tests/check_gpt2.py` after `make` with the checkpoint, NumPy and CPU PyTorch installed. The [reference](../tests/check_gpt2.py) starts with fixed prompt IDs, computes all 12 layers on the entire prefix each step, and compares its decoded text with the C++ output. It checks 12 greedy steps per prompt. Two implementations can pick the same tokens even when their individual logits differ.

| Prompt | What this exercises |
| --- | --- |
| `I want to change the` | The [five-token notebook example](../studynotes/gpt2.md#one-more-check) |
| `Once upon a time` | The prompt I also use to check that a reset works |
| `Hello, world!` | Punctuation and generated line breaks |
| `The capital of France is` | A five-token prefix and repeated words |

## Reproducing the Austen experiment

```sh
./build/gpt2 --demo
./build/gpt2 --prompt-file examples/austen.txt --greedy --tokens 20
python3 tests/check_gpt2.py --model model.safetensors --long
```

In PowerShell after pressing F11 on `main.cpp`, I use `.\main.exe --demo`. If I built [the project](../gpt2.dev), the command is `.\gpt2.exe --demo`.

The [input file](../examples/austen.txt) contains the opening sentence of [Jane Austen's *Pride and Prejudice*, chapter 1](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). The prompt reader drops the file's last newline. The demo tokenizes the sentence once before taking suffixes. In the four-token run, ` in` starts with a space and has ID 287. Typing `in` without that space would give a different experiment.

The last two IDs are `3656` and `13`. I remove both, take the last 4, 15 or 23 IDs and start each run at position 0. Every run starts with an empty cache. For the [rank](../main.cpp#L73-L82) I count how many logits are strictly higher than the score for `3656` and add one. The percentages use softmax over all 50,257 scores before any temperature or top-k adjustment.

Next I put `3656` back and compare the comma (`11`) with the full stop (`13`). For the actual continuations I start fresh, once with 23 tokens and once with 25. The [reference check](../tests/check_gpt2.py#L72-L107) starts with fixed IDs, verifies the input bytes against the file and independently generates all 29 and 20 tokens. It allows 0.01 percentage points of difference for the rounded probabilities.

### Crossing position 1023

The optional [`--long` test](../tests/check_gpt2.py#L110-L123) uses 125 lines of eight tokens each, then the 25-token sentence. First I predict from the last 1,024 IDs. Then I put the last 768 of those IDs and my new prediction through a fresh forward pass. The C++ output for those two steps matched PyTorch. This check can take a few minutes on CPU.

### The smaller models

The [A6 test](../tests/run.py#L55-L89) checked all 18 derivatives. My largest absolute difference from central differences was `4.7e-7`. The [A7 test](../tests/check_a7.py) checked the loss, two attention maps and 197 updated values across 21 tensors. The largest difference after one SGD step was `5e-7`.
