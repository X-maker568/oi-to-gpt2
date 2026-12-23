# Why did only three weights change?

[All 12 photos](README.md) · [Run this example](#run-it) · [Next · Predicting a token](prediction.md)

## A network with six weights

<p align="center"><a href="pages/01-forward-pass.jpg"><img src="pages/01-forward-pass.jpg" width="435" alt="Two inputs feed two hidden units and one output. I drew the weights on the arrows and the loss in the corner."></a><br><sub>Photo 01 of 12 · <a href="pages/01-forward-pass.jpg">Open full size</a></sub></p>

I wrote `1` and `2` on the left and put a `1` in the top right as the answer I wanted. The six numbers on the arrows are the weights. Each circle also gets a number of its own, the bias.

Following the arrows from left to right, I get

```text
top       1 × 0.5 + 2 × (-0.2) + 0.1 =  0.2
bottom    1 × 0.2 + 2 ×   0.4  - 1.5 = -0.5
```

The two middle circles use ReLU, which keeps positive numbers and turns negative ones into zero. So the output sees `0.2` and `0`. My prediction is `0.2 × 1 + 0 × (-0.5) + 0.2 = 0.4`. The squared error is **`(1 - 0.4)² = 0.36`**.

My notation changed a bit when I wrote [`forward()`](../exercises/A1.cpp#L8-L19). The `z` on paper is `h` in the code. The value after ReLU is `rh`.

## Updating the six weights

<p align="center"><a href="pages/02-weight-update.jpg"><img src="pages/02-weight-update.jpg" width="435" alt="Chain rule calculations for the first layer and the handwritten updates for all six weights."></a><br><sub>Photo 02 of 12 · <a href="pages/02-weight-update.jpg">Open full size</a></sub></p>

The line I like here is the one for `w5`, the arrow from the top circle to the output. The slope of the error at `0.4` is `2 × (0.4 - 1) = -1.2`. The arrow carries `0.2`, so its gradient is `-1.2 × 0.2 = -0.24`.

I used a step size of `0.05`. That gives me **`1 - 0.05 × (-0.24) = 1.012`**. It's the first number on the last line my program prints.

The bottom circle is the interesting one. The output would change if I could change that circle's value. I even got `0.6` for that derivative at the bottom of the first photo. But nudging `-0.5` a little still gives zero after ReLU. That's why [this line in the backward pass](../exercises/A1.cpp#L26-L35) clears the gradient.

```cpp
if(h[i-1][j]<=0)gb[i-1][j]=0;
```

The two arrows going in get zero gradient. The arrow going out carries zero. That's all three unchanged weights.

## Run it

I typed the diagram into [first-network.in](first-network.in). Each neuron gets one row with its incoming weights followed by its bias. The top circle gets `w1` and `w3` together. This is a separate example from the [usual A1 sample](../exercises/samples/A1.in).

From the root of the repository, use a C++11 compiler with libstdc++.

```sh
g++ -std=c++11 -O2 exercises/A1.cpp -o a1
./a1 < studynotes/first-network.in
```

In PowerShell, use `Get-Content studynotes/first-network.in | .\a1.exe` for the second line.

[The full output](first-network.ans) starts with the loss. Next come two lines per neuron for the weight gradients and the bias gradient. The `-0` in the output is just `-1.2` multiplied by the zero from ReLU. The last three lines are the [updated parameters](../exercises/A1.cpp#L38-L47).

| Circle | Weights and bias on paper | After the step |
| --- | --- | --- |
| Top | `0.5 -0.2 0.1` | `0.56 -0.08 0.16` |
| Bottom | `0.2 0.4 -1.5` | `0.2 0.4 -1.5` |
| Output | `1 -0.5 0.2` | `1.012 -0.5 0.26` |

## Change one number

In a copy of the input, change the bottom bias from `-1.5` to `-0.5`. Which weights stay the same now?

<details>
<summary>My answer</summary>

All six change. The bottom circle now outputs `0.5`, so the prediction drops to `0.15` and the loss is `0.7225`. In the last line, `-0.5` becomes `-0.4575`.

</details>

I could now handle one example. [A2](../exercises/A2.cpp#L20-L45) made me keep the weight gradients between examples and clear the temporary ones. That distinction comes up again [when I switch to matrices](prediction.md#finding-the-missing-sum).

[Next · Predicting a token](prediction.md) · [All 12 photos](README.md)
