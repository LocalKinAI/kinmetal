# kinMetal

An inference engine of our own for Apple's graphics processors, written in Rust on Metal for one
family of model at a time. Two families today, each an engine of its own in the one program
`kinmetal`, chosen by the model in the file: `qwen35moe` (ornith-1.5:35b), and `qwen4exp`
(Qwen3.8-Flash-Next, 84 GB, its experts read from the SSD, and Qwen4-35B-A3B). Because it is written for one family, it
is faster there than an engine for every model: ornith's replies are written about half again as fast
as through llama.cpp on the same machine; Flash-Next's a quarter to a third faster on a 48 GB MacBook
Pro, where llama.cpp has to keep its experts in host memory, and on a 96 GB Mac Studio, where llama.cpp
holds it all on the GPU, about a tenth faster writing short conversations, as fast in long ones, and
reading prompts as fast or faster but for one of 672 tokens (kinfer still gives it to llama.cpp there).
Qwen4-35B-A3B's stories are written a quarter faster on the Mac Studio and a sixth faster on the MacBook
Pro than through llama.cpp with its drafts, and its long prompts read a fifth slower on the one, a sixth on the other.

It is the engine behind [kinfer](https://github.com/LocalKinAI/kinfer) for the models it knows:
kinfer starts `kinmetal` for a model, hands it conversations already written out as the model reads
them, and gives back what it writes. Turns, thinking and functions stay kinfer's own.

**State: early.** Two families, two machines measured (an M3 Ultra and an M5 Max). Apache 2.0
(`LICENSE`; credits in `THIRD_PARTY.md`). kinfer v0.11.0 and later carry it beside kinfer and use it
for the models it knows unless `KINFER_METAL=0` (Qwen4-35B-A3B from v0.12.0); where it cannot run a model (too little room on the
GPU, a file it cannot read, an engine that ended) kinfer reads the model with llama.cpp as before.

## Flash-Next and Qwen4 (`flashnext/`, `flashnext-gpu/`, `gpu/src/serve_fn.rs`)

- `flashnext/`: the file read, all 13 kinds of weight decoded bit for bit as llama.cpp decodes them,
  and a CPU reference of the whole model checked stage by stage against llama.cpp (`fnref`).
- `flashnext-gpu/`: the engine. Dense weights on the GPU; the 50 GB of routed experts in an arena of
  slots read with `pread` past the cache as tokens ask for them: 24 GB on the 48 GB laptop (half the
  machine's memory), and where every expert fits in 60% of the memory room for all of them (52 GB on
  the 96 GB Mac Studio), all read in before the server's first question. A token is written in one command
  buffer where every expert has room (a few where they do not), the router on the GPU with a slot map,
  a mix's small steps inside its products; a prompt is read a block at a time with Metal 4 matrix
  products (16-bit on an M5's own units), its experts by tiles of 32, 16 and 8 of a stretch of up to
  8,192 tokens, read ahead while the GPU works; where every expert is in the arena, a prompt of up to
  2,048 tokens is one command buffer, its experts grouped by the GPU. `fngpu check | chain | write | readcheck` are its
  tests.
- The model's sizes are read from the file: Flash-Next's 48 blocks, 2,560 wide, 512 experts of which
  10 a token, or Qwen4-35B-A3B's 40 (and an MTP block), 2,048 wide, 256 experts of which 8, its
  merged tensors read as views and its IQ2/IQ1 kinds decoded.
- Served as ornith is (the same addresses and held replies), one conversation at a time, two places
  kept to go back to (after the system's turn, where the model's last turn begins). Pictures where
  the model has a projector (Qwen4; kinfer reads the picture and hands over its cells, each turned
  by its row and column as llama.cpp turns them).
- Drafting with the model's MTP block, where it has one (Qwen4; `draft.rs`): a guess from the head,
  checked in one pass of two tokens, the state rolled back when it is wrong. Bit for bit the reply
  written without it; paused while too few guesses are right to pay. `FN_MTP=0` turns it off.
- Bytes that are not UTF-8 go out as U+FFFD (`kinfer_core::tok::whole`), in both servers: before,
  everything after them was held back until the reply ended.

## What it does

- Reads a GGUF file as it is: the 4-bit weights where the file lies in memory, nothing copied, so the
  pages are the system's own copy of the file and loading again is a matter of seconds.
- Several conversations at once, each on a seat that keeps what it has read: a request that begins
  like an earlier one reads only the rest.
- Room for 65,536 tokens in all as kinfer starts it: four conversations of 16,384, and shared out anew,
  two of 32,768 or one of 65,536, for a conversation too long for its share (`KGPU_CTX`, `KGPU_SLOTS`,
  `KGPU_FLEX=1`). A turn that goes on from the last reads only what is new.
- Guesses the next token with the model's own head and takes the guess back when wrong: every token
  is still the one the model chose.
- Pictures: their cells come as vectors from the model's projector (llama.cpp's, run by kinfer) and
  are read at their rows and columns.
- Answers kinfer's and Ollama's requests on `127.0.0.1` (`/api/chat`, `/api/generate`,
  `/v1/chat/completions`).
- Lets its client choose every token (`/hold/open`, `/hold/next`, `/hold/row`, `/hold/close`): it says
  what may follow, the likeliest 512 tokens or all of the vocabulary, and is told what does. kinfer holds
  a reply to JSON or a schema that way, with the grammar and the sampler of its llama.cpp path.

## Measured

Tokens a second, ornith-1.5:35b, temperature 0, one conversation unless said.

| | llama.cpp path in kinfer | kinMetal |
|---|---|---|
| a story written, through kinfer (M3 Ultra) | 102 | 154 |
| JSON written, through kinfer (M3 Ultra) | 143 | 191 |
| a function call, through kinfer (M3 Ultra) | 142 | 187 |
| a reply about a picture (M3 Ultra) | 100–106 | 135–155 |
| a reply held to a schema (M3 Ultra) | | 140 |
| a 1,775-token question read (M3 Ultra) | 2,005–2,075 | 2,200–2,230 |
| four conversations at once, together (M3 Ultra) | 201–213 | 256 |

On an M5 Max, through kinfer against its llama.cpp path: a story 132 → 170, JSON 185 → 211, a function
call 178 → 209, a 1,600-token question read at 3,240 → 4,110.

Qwen3.8-Flash-Next IQ3_S on the M3 Ultra, every expert in the arena, tokens a second (kinMetal's own
server; llama.cpp through kinfer, the same prompts, the same hour):

| | llama.cpp path in kinfer | kinMetal |
|---|---|---|
| written after a 385 / 672 / 866-token prompt | 45.5–46.0 | 49.3–51.6 |
| written after a 7,495-token prompt | 43.8–44.3 | 44.5 |
| a 385 / 672-token prompt read | 624 / 730 | 628 / 701 |
| a 866-token prompt read | 657 | 734 |
| a 3,568 / 7,495-token prompt read | 754 / 749 | 792 / 786 |

It costs more memory than the llama.cpp path (about 31 GB with the model loaded against 24) and a second
more to load again after idling on the M3 Ultra (3.6 s against 2–3).

Qwen4-35B-A3B GSQ-RCO IQ3_XXS through kinfer v0.12.0, a fresh server each run, a 7,481-token prompt and
200 tokens written after it, then a story; tokens a second:

| | llama.cpp path in kinfer, drafting | kinMetal, drafting |
|---|---|---|
| the prompt read (M3 Ultra) | 1,490–1,535 | 1,206–1,208 |
| written after it (M3 Ultra) | 74.1–79.8 | 74.6–75.5 |
| a story (M3 Ultra) | 73.8–75.5 | 94.3–96.1 |
| the prompt read (M5 Max) | 2,043–2,064 | 1,728–1,730 |
| written after it (M5 Max) | 101.7–102.0 | 102.4–103.6 |
| a story (M5 Max) | 96.0–97.6 | 112.7–113.2 |

A token costs about 674 orders to the GPU against ornith's 363, nearly a third of its time spent mixing
the four streams, so Qwen4 writes at about half ornith's speed.

## Build and run

```
cargo build --release -p kinfer-gpu    # the program is target/release/kinmetal
target/release/kinmetal MODEL.gguf serve 11598
```

Inside kinfer (v0.11.0 and later): on unless `KINFER_METAL=0`, the program where `KINFER_METAL_BIN`
says, beside kinfer (where kinfer's releases put it), or in `~/.kinfer/bin`.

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

Other families; the head's guesses for a conversation with pictures; sound; Macs other than the two
measured (an M1, M2 or M4 has not run it).
