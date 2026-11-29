// picks_dump.c: the experts llama.cpp picks, layer by layer and token by token, while it reads a prompt and then
// WRITES a reply to it (the likeliest token each time): what an arena of experts has to serve once a conversation is
// under way. After the first fork's flashnext/tools/llama_dump.c (the way of loading and of watching the graph is
// its own; this keeps only `ffn_moe_topk-<layer>` and goes on generating).
// The model runs on the processor only, its file mapped.
//
//   clang -O2 -I <headers> -o picks_dump tools/picks_dump.c <dir>/libllama.0.dylib <dir>/libggml.0.dylib \
//         <dir>/libggml-base.0.dylib -Wl,-rpath,<dir>
//   picks_dump <first shard> <out dir> <threads> <tokens to write> <file with the prompt's text>
//
// In <out dir>: ffn_moe_topk-<layer>.bin (32-bit numbers, ten a token, every token taken in: the prompt's, then the
// reply's), meta.txt (the prompt's tokens, the reply's tokens taken in, seconds), reply.txt.
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define LAYERS 64
static int GEN[8192];
static int32_t *PICK[LAYERS];
static size_t N[LAYERS], CAP[LAYERS];

static bool on_tensor(struct ggml_tensor *t, bool ask, void *user) {
    (void)user;
    if (strncmp(t->name, "ffn_moe_topk-", 13)) return !ask;
    if (ask) return true;
    int l = atoi(t->name + 13);
    if (l < 0 || l >= LAYERS || t->type != GGML_TYPE_I32) { fprintf(stderr, "%s: not what was expected\n", t->name); exit(1); }
    size_t n = (size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
    if (N[l] + n > CAP[l]) { CAP[l] = (N[l] + n) * 2; PICK[l] = realloc(PICK[l], CAP[l] * 4); }
    // (a view with a stride of its own: gathered number by number into the tensor's own order, ten a token)
    const char *base = (const char *)t->data;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) for (int64_t i0 = 0; i0 < t->ne[0]; i0++)
        memcpy(&PICK[l][N[l]++], base + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], 4);
    return true;
}

static void quiet(enum ggml_log_level level, const char *text, void *user) { (void)user; if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr); }
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec / 1e9; }

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "picks_dump <first shard> <out dir> <threads> <tokens to write> <prompt file>\n"); return 2; }
    const char *out = argv[2];
    int threads = atoi(argv[3]), want = atoi(argv[4]);
    FILE *pf = fopen(argv[5], "rb");
    if (!pf) { perror(argv[5]); return 1; }
    static char text[1 << 20];
    size_t tl = fread(text, 1, sizeof text - 1, pf);
    fclose(pf);
    while (tl > 0 && text[tl - 1] == '\n' && !getenv("KEEP_NEWLINE")) tl--;   // (an editor's last line end is not the prompt's)
    if (getenv("END_NEWLINE")) text[tl++] = '\n';
    text[tl] = 0;
    mkdir(out, 0755);
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "the model did not load\n"); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    static llama_token toks[32768];
    int n = llama_tokenize(vocab, text, (int)tl, toks, 32768, false, true);
    if (n <= 0) { fprintf(stderr, "no tokens\n"); return 1; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + want + 64;
    cp.n_batch = n + 64;
    cp.n_ubatch = n + 64;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.op_offload = false;      // nothing handed to the graphics processor
    cp.offload_kqv = false;
    cp.cb_eval = on_tensor;
    cp.cb_eval_user_data = NULL;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "no context\n"); return 1; }

    struct llama_batch b = llama_batch_init(n + 64, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = getenv("LAST_ONLY") ? i == n - 1 : 1; }   // (every position asked for: else the last layer is worked out for the last token only, and its picks are not all there)
    b.n_tokens = n;
    double t0 = now();
    if (llama_decode(ctx, b)) { fprintf(stderr, "llama_decode failed on the prompt\n"); return 1; }
    double t1 = now();
    char path[1200];
    snprintf(path, sizeof path, "%s/reply.txt", out);
    FILE *rf = fopen(path, "w");
    int taken = 0, pos = n;
    for (int k = 0; k < want; k++) {
        const float *lg = llama_get_logits_ith(ctx, -1);
        int best = 0;
        for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
        if (llama_vocab_is_eog(vocab, best)) { fprintf(rf, "\n[the reply ended here]\n"); break; }
        char piece[256];
        int pl = llama_token_to_piece(vocab, best, piece, sizeof piece, 0, true);
        if (pl > 0) fwrite(piece, 1, pl, rf);
        GEN[taken] = best;
        b.token[0] = best; b.pos[0] = pos++; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
        if (llama_decode(ctx, b)) { fprintf(stderr, "llama_decode failed while writing\n"); return 1; }
        taken++;
    }
    double t2 = now();
    fclose(rf);
    int layers = 0;
    for (int l = 0; l < LAYERS; l++) {
        if (!N[l]) continue;
        layers++;
        // (LAST_ONLY=1, for a long prompt: only the last position asks for logits, and the last layer is then
        // worked out for that one alone: its picks are fewer, and written as they are)
        if (N[l] != (size_t)(n + taken) * 10 && !getenv("LAST_ONLY")) { fprintf(stderr, "layer %d: %zu picks for %d tokens\n", l, N[l], n + taken); return 1; }
        snprintf(path, sizeof path, "%s/ffn_moe_topk-%d.bin", out, l);
        FILE *f = fopen(path, "wb");
        fwrite(PICK[l], 4, N[l], f);
        fclose(f);
    }
    // the tokens taken in, the prompt's then the reply's, one a line; and (VOCAB=1) every token's text, for a
    // program without a tokenizer of its own to print what it writes: a 16-bit length, then the bytes
    snprintf(path, sizeof path, "%s/tokens.txt", out);
    FILE *kf = fopen(path, "w");
    for (int i = 0; i < n; i++) fprintf(kf, "%d\n", toks[i]);
    for (int i = 0; i < taken; i++) fprintf(kf, "%d\n", GEN[i]);
    fclose(kf);
    if (getenv("VOCAB")) {
        snprintf(path, sizeof path, "%s/vocab.bin", out);
        FILE *vf = fopen(path, "wb");
        for (int i = 0; i < nv; i++) {
            char piece[512];
            int pl = llama_token_to_piece(vocab, i, piece, sizeof piece, 0, true);
            unsigned short len = pl > 0 ? (unsigned short)pl : 0;
            fwrite(&len, 2, 1, vf);
            fwrite(piece, 1, len, vf);
        }
        fclose(vf);
    }
    snprintf(path, sizeof path, "%s/meta.txt", out);
    FILE *mf = fopen(path, "w");
    fprintf(mf, "prompt %d\nreply %d\nlayers %d\nprompt_s %.2f\nreply_s %.2f\n", n, taken, layers, t1 - t0, t2 - t1);
    fclose(mf);
    printf("%d tokens of prompt read in %.1f s (%.1f tok/s), %d tokens written in %.1f s (%.2f tok/s); %d layers' picks in %s\n",
           n, t1 - t0, n / (t1 - t0), taken, t2 - t1, taken / (t2 - t1 + 1e-9), layers, out);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
