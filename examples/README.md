# The opening of Pride and Prejudice

I kept the full stop in [austen.txt](austen.txt). From the [project root](../README.md#run-gpt-2), run

```sh
./gpt2 --demo
./gpt2 --prompt-file examples/austen.txt --greedy --tokens 20
```

The first command hides the last word and the full stop, then tries the complete sentence. The second command uses the whole line as written. It should give you the same 20 tokens as the second run in the demo.

For another book, save a passage in a separate UTF-8 file and pass its path to `--prompt-file`. Leave off `--greedy` to sample a different continuation.
