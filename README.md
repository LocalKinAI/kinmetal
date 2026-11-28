# kinMetal

An inference engine of our own for Apple's graphics processors, written in Rust on Metal for one
family of model at a time. Today that family is `qwen35moe` (ornith-1.5:35b). Because it is written
for one family, it is faster there than an engine for every model: a reply is written about half
again as fast as through llama.cpp on the same machine.

It is the engine behind [kinfer](https://github.com/LocalKinAI/kinfer) for the models it knows:
kinfer starts `kinmetal` for a model, hands it conversations already written out as the model reads
them, and gives back what it writes. Turns, thinking and functions stay kinfer's own.

**State: private, early.** One family, two machines measured (an M3 Ultra and an M5 Max), no
releases, no license yet.

## What it does

- Reads a GGUF file as it is (4- and 6-bit weights stay as they are on the graphics processor).
- Several conversations at once, each on a seat that keeps what it has read: a request that begins
  like an earlier one reads only the rest.
- Conversations of 32,768 tokens (`KGPU_CTX`, up to 131,072).
- Guesses the next token with the model's own head and takes the guess back when wrong: every token
  is still the one the model chose.
- Pictures: their cells come as vectors from the model's projector (llama.cpp's, run by kinfer) and
  are read at their rows and columns.
- Answers kinfer's and Ollama's requests on `127.0.0.1` (`/api/chat`, `/api/generate`,
  `/v1/chat/completions`).

## Measured

Tokens a second, ornith-1.5:35b, temperature 0, one conversation unless said.

| | llama.cpp path in kinfer | kinMetal |
|---|---|---|
| a story written, through kinfer (M3 Ultra) | 102 | 154 |
| JSON written, through kinfer (M3 Ultra) | 143 | 191 |
| a function call, through kinfer (M3 Ultra) | 142 | 187 |
| a reply about a picture (M3 Ultra) | 100–106 | 135–155 |
| a 1,775-token question read (M3 Ultra) | 2,005–2,075 | 2,200–2,230 |
| four conversations at once, together (M3 Ultra) | 201–213 | 256 |

On an M5 Max, by itself: 168 written (JSON 212), a 1,775-token question read at about 4,200.

## Build and run

```
cargo build --release -p kinfer-gpu    # the program is target/release/kinmetal
target/release/kinmetal MODEL.gguf serve 11598
```

Inside kinfer (its `kinmetal` branch, not merged yet): `KINFER_METAL=1`, and the program where
`KINFER_METAL_BIN` says, beside kinfer, or in `~/.kinfer/bin`.

Other commands, for checking: `ornith <message> [n]` writes a reply, `ocheck <message>` compares the
graphics processor with the slow working-out on the processor after every layer, `oprof` says where
a token's time goes.

## Layout

- `gpu/`: kinMetal. `ornith.rs` the family and its reference on the processor, `ornith_gpu.rs` the
  engine a token at a time, `ornith_batch.rs` many tokens at a time, `serve.rs` the requests,
  `tools.rs` functions.
- `infer/`: `kinfer-core`, without the standard library: GGUF, tokenizers, requests, small families
  on the processor.
- `kernel/`, `cli/`: where this began, as a small operating system in Rust that boots in QEMU and
  runs a small model on `kinfer-core` (`run.sh`).
- `check/`: scripts that compare with kinfer and Ollama; `check/kit` is the whole regression as it
  is run on our machine (its paths are that machine's), `check/saved` the replies a build must give
  word for word.

## Not done

Other families; the head's guesses for a conversation with pictures; sound; replies held to a
grammar; packaging with kinfer's releases.
