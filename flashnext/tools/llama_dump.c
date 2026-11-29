// llama_dump.c: what llama.cpp computes for a prompt, written out for a model part of ours to be checked against.
// The model runs on the processor only (no layer on the graphics processor, no product handed to it), its file mapped; every tensor the
// model's graph names (cb(): "hc_init", "l_last-12", "result_output", ...) is written as it was computed.
//
//   clang -O2 -I <headers> -o llama_dump tools/llama_dump.c <dir>/libllama.0.dylib <dir>/libggml.0.dylib \
//         <dir>/libggml-base.0.dylib -Wl,-rpath,<dir>
//   llama_dump <first shard> <out dir> all|main|main-nopicks|none <threads> "<text>"   (or: @file with token ids, one a line)
//
// The headers are those of the library's own source (llama.cpp b11998 with kinfer's patches: include/llama.h and
// ggml/include/*.h). In <out dir>: tokens.txt, manifest.tsv (file, name, type, ne0..ne3, bytes), one file a tensor
// (raw, in the tensor's own order: ne0 runs fastest), logits.f32 (every position's, n_tokens x n_vocab).
// "main" keeps the tensors a layer hands on (model.input_embed, hc_init, ple_*, l_last, h_nextn, result_*).
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *OUT;
static FILE *MAN;
static int ALL, NONE, NOPICKS, NSEEN;
static char SEEN[20000][72];

static int wanted(const char *n) {
    if (!n[0] || !strncmp(n, "node_", 5) || !strncmp(n, "leaf_", 5)) return 0;
    if (ALL) return 1;
    if (NOPICKS && !strncmp(n, "ffn_moe_topk", 12)) return 0;
    static const char *keep[] = {"model.input_embed", "hc_init", "ple_", "l_last", "h_nextn", "result_norm", "result_output", "inp_", "ffn_moe_topk", NULL};
    for (int i = 0; keep[i]; i++) if (!strncmp(n, keep[i], strlen(keep[i]))) return 1;
    return 0;
}

static bool on_tensor(struct ggml_tensor *t, bool ask, void *user) {
    (void)user;
    if (ask) return wanted(t->name);
    if (!wanted(t->name)) return true;
    // a name met again (a layer names several steps alike) is numbered
    int again = 0;
    for (int i = 0; i < NSEEN; i++) if (!strcmp(SEEN[i], t->name)) again++;
    if (NSEEN < 20000) strncpy(SEEN[NSEEN++], t->name, 71);
    char file[256], path[1200];
    snprintf(file, sizeof file, "%s%s%.0d.bin", t->name, again ? "#" : "", again);
    for (char *c = file; *c; c++) if (*c == '/' || *c == ' ') *c = '_';
    size_t nb = ggml_nbytes(t);
    const char *note = "";
    if (nb > ((size_t)256 << 20)) note = "skipped: over 256 MB";
    else if (!ggml_is_contiguous(t) && ggml_blck_size(t->type) != 1) note = "skipped: a view of blocks that is not in order";
    // (a view's bytes in its own order: its numbers times a number's size)
    if (!ggml_is_contiguous(t) && ggml_blck_size(t->type) == 1) nb = (size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]) * ggml_type_size(t->type);
    fprintf(MAN, "%s\t%s\t%s\t%lld\t%lld\t%lld\t%lld\t%zu\t%s\n", file, t->name, ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], nb, note);
    if (note[0]) return true;
    snprintf(path, sizeof path, "%s/%s", OUT, file);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return true; }
    if (ggml_is_contiguous(t)) {
        void *buf = malloc(nb ? nb : 1);
        ggml_backend_tensor_get(t, buf, 0, nb);
        fwrite(buf, 1, nb, f);
        free(buf);
    } else {
        // a view (permuted, or a stride of its own): gathered number by number into the tensor's own order
        const char *base = (const char *)t->data;
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) for (int64_t i0 = 0; i0 < t->ne[0]; i0++)
            fwrite(base + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], ggml_type_size(t->type), 1, f);
    }
    fclose(f);
    return true;
}

static void quiet(enum ggml_log_level level, const char *text, void *user) { (void)user; if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr); }

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "llama_dump <first shard> <out dir> all|main <threads> \"<text>\" | @ids\n"); return 2; }
    // (none: nothing is watched, the run a server makes; main-nopicks: as main, the experts picked left unwatched)
    OUT = argv[2]; ALL = !strcmp(argv[3], "all"); NONE = !strcmp(argv[3], "none"); NOPICKS = !strcmp(argv[3], "main-nopicks");
    int threads = atoi(argv[4]);
    mkdir(OUT, 0755);
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;   // the weights stay as the file has them, mapped: no copy repacked for the processor
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "the model did not load\n"); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);

    llama_token toks[4096]; int n = 0;
    if (argv[5][0] == '@') {
        FILE *f = fopen(argv[5] + 1, "r"); int id;
        if (!f) { perror(argv[5] + 1); return 1; }
        while (n < 4096 && fscanf(f, "%d", &id) == 1) toks[n++] = id;
        fclose(f);
    } else {
        n = llama_tokenize(vocab, argv[5], (int)strlen(argv[5]), toks, 4096, false, true);
    }
    if (n <= 0) { fprintf(stderr, "no tokens\n"); return 1; }

    char path[1200];
    snprintf(path, sizeof path, "%s/tokens.txt", OUT);
    FILE *tf = fopen(path, "w");
    for (int i = 0; i < n; i++) fprintf(tf, "%d\n", toks[i]);
    fclose(tf);
    snprintf(path, sizeof path, "%s/manifest.tsv", OUT);
    MAN = fopen(path, "w");

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 1024;
    cp.n_ubatch = 1024;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    // Nothing handed to the graphics processor: with its default (op_offload) llama.cpp gives every product of 32
    // tokens or more to Metal even when no layer is offloaded, and the run is then not the processor's. FN_OFFLOAD=1
    // leaves that default on (the run a server with -ngl 0 makes).
    cp.op_offload = getenv("FN_OFFLOAD") != NULL;
    cp.offload_kqv = false;
    cp.cb_eval = NONE ? NULL : on_tensor;
    cp.cb_eval_user_data = NULL;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "no context\n"); return 1; }

    struct llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = n;
    int rc = llama_decode(ctx, b);
    if (rc) { fprintf(stderr, "llama_decode: %d\n", rc); return 1; }
    snprintf(path, sizeof path, "%s/logits.f32", OUT);
    FILE *lf = fopen(path, "wb");
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), 4, nv, lf);
    fclose(lf);
    fprintf(MAN, "logits.f32\t(llama_get_logits_ith, every position)\tf32\t%d\t%d\t1\t1\t%zu\t\n", nv, n, (size_t)nv * n * 4);
    fclose(MAN);
    // the likeliest next token after the last one, to read at a glance
    const float *last = llama_get_logits_ith(ctx, n - 1); int best = 0;
    for (int i = 1; i < nv; i++) if (last[i] > last[best]) best = i;
    printf("%d tokens; the likeliest next: %d (%.4f); %d tensors written to %s\n", n, best, last[best], NSEEN, OUT);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
