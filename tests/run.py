"""Run from a checkout after make all exercises. No third-party packages needed."""
import argparse
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "exercises" / "samples"


def run(name, *args, data="", expect=0, timeout=60, with_stderr=False):
    exe = ROOT / "build" / (name + (".exe" if os.name == "nt" else ""))
    result = subprocess.run([str(exe), *args], cwd=ROOT, input=data, capture_output=True,
                            encoding="utf-8", timeout=timeout)
    if result.returncode != expect:
        raise AssertionError(f"{name} exited with {result.returncode}\n{result.stdout}\n{result.stderr}")
    if with_stderr:
        return result.stdout, result.stderr
    return result.stdout


def compare(name, got, expected, tolerance=1e-6):
    if len(got) != len(expected):
        raise AssertionError(f"{name} printed {len(got)} numbers, expected {len(expected)}")
    for i, (a, b) in enumerate(zip(got, expected), 1):
        if not math.isclose(a, b, abs_tol=tolerance, rel_tol=0.0):
            raise AssertionError(f"{name}, number {i}: got {a}, expected {b}")


def examples():
    for name in ("A1", "A2", "A2_vector", "A3", "A4", "A5", "A6", "A7"):
        base = SAMPLES / name.split("_")[0]
        got = run(name, data=base.with_suffix(".in").read_text()).split()
        expected = base.with_suffix(".ans").read_text().split()
        compare(name, list(map(float, got)), list(map(float, expected)))
        print(f"{name} passed")

    notebook = ROOT / "studynotes" / "first-network"
    output = run("A1", data=notebook.with_suffix(".in").read_text()).split()
    expected = notebook.with_suffix(".ans").read_text().split()
    compare("A1 notebook", list(map(float, output)), list(map(float, expected)))
    print("A1 matched the handwritten example.")

    # The right token has a very small probability. log(softmax(x)) would hit log(0).
    loss = run("A3", data="2 0.1\n0 -1000\n0 0\n1\n1 2\n1 2\n0.2\n").split()[0]
    compare("A3 loss", [float(loss)], [1000.0])
    # 499 training rows leave no space for another row with a positive index.
    batch = "2 1 1 1 0.1\n1 0\n1 0\n1 -1\n0 0\n499\n" + "1 2\n" * 499
    sampled = run("A4", data=batch + "2\n1\n0 0.99999\n").split()[-2:]
    compare("A4 sampling", list(map(float, sampled)), [1, 2])


def check_a6():
    # Perturb one number at a time. A6 prints dWQ, dWK, dWV, dX in that order.
    x = [0.2, -0.3, 0.7, 0.1, -0.4, 0.6]
    weights = [0.4, 0.1, -0.2, 0.9, -0.3, 0.4, 0.8, 0.2, 0.5, -0.7, 0.3, 0.9]
    y = [0.1, 0.3, -0.8, 0.6, 0.0, -0.1]
    values = weights + x

    def loss(v):
        def project(k):
            return [[v[i] * v[k+j] + v[i+1] * v[k+2+j] for j in range(2)]
                    for i in range(12, 18, 2)]

        q, key, val = project(0), project(4), project(8)
        result = 0.0
        for i in range(3):
            scores = [math.exp(sum(a*b for a, b in zip(q[i], row)) / math.sqrt(2))
                      for row in key[:i+1]]
            for col in range(2):
                out = sum(s * val[j][col] for j, s in enumerate(scores)) / sum(scores)
                result += (out - y[2*i+col]) ** 2
        return result

    data = "3 2\n" + " ".join(map(str, x + weights + y)) + "\n"
    output = list(map(float, run("A6", data=data).split()))
    compare("A6 loss", output[6:7], [loss(values)])
    step = 1e-5
    estimated = []
    for i in range(len(values)):
        plus, minus = values.copy(), values.copy()
        plus[i] += step
        minus[i] -= step
        estimated.append((loss(plus) - loss(minus)) / (2 * step))
    compare("A6 gradients", output[7:], estimated)
    error = max(abs(a-b) for a, b in zip(output[7:], estimated))
    print(f"A6 checked all {len(estimated)} derivatives. Max absolute error {error:.2g}")


def check_positions():
    data = (SAMPLES / "A7.in").read_text().split()
    c, d, heads, _, length = map(int, data[:5])
    start = 6 + c * d  # Skip the six header values and the token embeddings.
    data[start:start+length*d] = ["0"] * (length*d)
    numbers = run("A7", data=" ".join(data)).split()
    for h in range(heads):
        row = 1 + h * length * length + (length - 1) * length
        compare("A7 repeated token", [float(numbers[row])], [float(numbers[row+2])])
    compare("A7 head 2", [float(numbers[row])], [0.375683])
    print("A7 repeated tokens have equal attention weights with positions set to zero.")


def check_model(path):
    report = run("gpt2", path, "--check")
    if "124439808 parameters loaded." not in report:
        raise AssertionError("Unexpected parameter count")
    demo = run("gpt2", path, "--demo", timeout=180)
    first = " wife, and that the best of men are not to be found in a state of love, but in a state of want of a wife."
    second = " But it is not so with the whole world. The whole world is in need of a wife."
    if "GPT-2  >" + first + "\n" not in demo or "GPT-2  >" + second + "\n" not in demo:
        raise AssertionError(f"Austen example changed\n{demo}")
    plain = run("gpt2", path, "--greedy", "--tokens", "20", "--prompt-file", "examples/austen.txt")
    if plain != second + "\n":
        raise AssertionError("The complete sentence gave different answers in the demo and the CLI")
    print("Both Austen continuations matched the README.")

    prompt = "I want to change the"
    suffix = run("gpt2", path, "--prompt", prompt, "--tokens", "7", "--greedy")
    if suffix != " way we think about the world.\n":
        raise AssertionError(f"Notebook example changed: {suffix!r}")
    prefix = "Once upon a time"
    args = (path, "--greedy", "--tokens", "12")
    other = run("gpt2", *args, "--prompt", prefix).rstrip("\r\n")
    if other != ", the world was a place of great beauty and great danger":
        raise AssertionError(f"Unexpected continuation {other!r}")

    lines = "Hello,\n\nworld!"
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "two lines.txt"
        file.write_bytes(b"\xef\xbb\xbfHello,\r\n\r\nworld!\r\n")
        file_result = run("gpt2", *args, "--prompt-file", str(file))
    if file_result != run("gpt2", *args, "--prompt", lines):
        raise AssertionError("File input changed a multi-line prompt")

    data = (f"{prefix}\n/paste\n{lines}\n/end\n{prefix}\n"
            f"/tokens 3\n{prompt}\n/tokens 4\n/more\n/exit\n")
    session = run("gpt2", *args, data=data, timeout=180)
    if session.count("GPT-2  > " + prefix + other) != 2:
        raise AssertionError("A previous prompt changed the next answer")
    if "GPT-2  > " + lines + file_result not in session:
        raise AssertionError("Pasting a paragraph changed the result")
    if "GPT-2  > " + prompt + " way we think\n" not in session or "GPT-2  > about the world.\n" not in session:
        raise AssertionError("/more lost part of the prefix")
    _, error = run("gpt2", *args, "--prompt", "", expect=1, with_stderr=True)
    if "empty" not in error:
        raise AssertionError("An empty prompt needs a helpful error")
    print("GPT-2 passed weight checks, greedy decoding, prompt reset, /paste, /more and file input.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, help="also run the full GPT-2 checkpoint")
    args = parser.parse_args()
    print(run("gpt2", "--self-test").rstrip())
    run("gpt2", "--tokens", "0", expect=1)
    run("gpt2", "--tokens", "1025", expect=1)
    run("gpt2", "--demo", "--prompt", "Hi", expect=1)
    run("gpt2", "--prompt", "Hi", "--prompt-file", "examples/austen.txt", expect=1)
    run("gpt2", "--prompt-file", "missing-input-file.txt", expect=1)
    if "use --check" not in run("gpt2", "--check", "--prompt", "Hi", expect=1):
        raise AssertionError("--check cannot generate a continuation")
    examples()
    check_a6()
    check_positions()
    if args.model:
        check_model(str(args.model.resolve()))
