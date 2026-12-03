# Credits

kinMetal is our own code, under the license in `LICENSE`, and carries no other project's code or libraries.

- **llama.cpp and ggml** (MIT, <https://github.com/ggml-org/llama.cpp>): the GGUF format, the block
  layouts of the quantized weights that kinMetal decodes bit for bit as ggml does, and the models'
  arithmetic, which kinMetal was checked against stage by stage (build b11998).
- **Strata** (MIT): where `flashnext-gpu/src/arena.rs` and `flashnext-gpu/src/kernels.metal` say so,
  an idea of how its engine streams experts from the SSD and cuts a block into lanes.
