# Sources and licenses

The [project license](../LICENSE) covers the original code and documentation. These files have their own notices.

| File | Source | Notice |
| --- | --- | --- |
| [json.hpp](json.hpp) | [nlohmann/json 3.11.3](https://github.com/nlohmann/json/tree/v3.11.3), unmodified single header used to read the safetensors header | [MIT](nlohmann-json.LICENSE) |
| [vocab.bpe](../vocab.bpe) | [OpenAI GPT-2 124M merge rules](https://openaipublic.blob.core.windows.net/gpt-2/models/124M/vocab.bpe), unmodified | [OpenAI modified MIT](openai-gpt2.LICENSE) |
| [unicode_categories.h](../unicode_categories.h) | The category ranges were generated from [Unicode 15.1](https://www.unicode.org/versions/Unicode15.1.0/) character data for the tokenizer. | [Unicode license](unicode.LICENSE) |

I used the opening sentence of Jane Austen's [*Pride and Prejudice*, chapter 1](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) as the [demo input](../examples/austen.txt). The two continuations in the README are GPT-2 output.

The [BPE reader](../tokenizer.h#L38-L52) assigns IDs in file order. Swapping two lines in `vocab.bpe` would change which embedding rows their tokens use.

The GPT-2 small checkpoint is a separate download from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2). The [download script](../tools/get_model.py) uses a [fixed revision](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors). The weights are excluded from Git.

| File | SHA-256 |
| --- | --- |
| `model.safetensors` | `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` |
| `vocab.bpe` | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| `json.hpp` | `9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6` |

For the original GPT-2 implementation, see OpenAI's [byte-level tokenizer](https://github.com/openai/gpt-2/blob/master/src/encoder.py) and [model code](https://github.com/openai/gpt-2/blob/master/src/model.py).
