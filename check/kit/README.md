# The regression kit

As it is run on our machine: the scripts expect one another in `/tmp`, the engine in `~/kinfer-bare`,
results in `~/kinfer-bench/conc`, kinfer on 11590 and Ollama on 11434. Copy them to `/tmp` first.

- `run.sh TAG`: the whole set against a build (replies, reading speed fresh and after a rest, long
  questions, several at once, places to go back to, functions, speed beside kinfer and Ollama).
  `cmpr.py ../saved/replies-direct.json replies-TAG.json TAG` then says whether the replies are word
  for word the saved ones; the same for `longq-direct.json`.
- `mixed_only.sh BINARY`: the one saved reply that sits on a close call, by itself.
- `via_kinfer.py URL TAG`: requests through a kinfer (thinking, functions, long questions).
- `pic_metal.py URL out.json`, `pic_cmp.py a.json b.json`, `pic_extra.py`: pictures through a kinfer.
- `hold_test.py URL`: replies held to a format, sampling options of the caller's, a question too long
  for a seat, a held reply beside a plain one. `flex_test.py out.json [rest]`: the engine by itself
  with its room shared out anew (start it with `KGPU_CTX=16384 KGPU_SLOTS=4 KGPU_FLEX=1`).
- `pictop.sh`, `pictop_cpu.sh`, `laycmp*.sh`: what may follow a picture, kinMetal against llama.cpp,
  with the probe in `kinfer-probe/` (two files for kinfer's tree: `zz_pictop_test.go` into
  `internal/metalengine`, `zz_probe.go` into `internal/llama`; `go test -c ./internal/metalengine`).

Before starting an engine look at what kinfer and Ollama hold: three copies of the model do not fit.
