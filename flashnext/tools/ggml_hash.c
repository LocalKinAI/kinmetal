// ggml_hash.c: every tensor of a list (fnref list) decoded by llama.cpp's own library and summed up as fnref does,
// so that the two programs' lines can be compared: the proof that src/quant.rs decodes as that library does.
//
//   clang -O2 -o ggml_hash tools/ggml_hash.c <dir>/libggml-base.0.dylib -Wl,-rpath,<dir> -lpthread
//   fnref list <shards> | ./ggml_hash [threads] [name first count]
//
// Only two declarations of ggml.h (b11998) are used, written out here: the traits of a type and its to_float.
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef void (*to_float_t)(const void *x, float *y, int64_t k);
struct ggml_type_traits {
    const char *type_name;
    int64_t blck_size;
    int64_t blck_size_interleave;
    size_t type_size;
    bool is_quantized;
    to_float_t to_float;
    void *from_float_ref;
};
const struct ggml_type_traits *ggml_get_type_traits(int type);

#define CHUNK ((int64_t)1 << 22)
#define SEED 0xcbf29ce484222325ull
static inline uint64_t mix(uint64_t h, uint32_t w) { return (h ^ (uint64_t)w) * 0x00000100000001b3ull; }

struct tensor { char name[128]; int kind; int64_t values; const uint8_t *data; int64_t bytes; uint64_t *sums; int64_t chunks; };
struct job { int t; int64_t c; };
static struct tensor *T; static int NT;
static struct job *J; static int64_t NJ;
static atomic_long next_job;

static void *run(void *arg) {
    (void)arg;
    float *out = malloc(CHUNK * sizeof(float));
    for (;;) {
        long k = atomic_fetch_add(&next_job, 1);
        if (k >= NJ) break;
        struct tensor *t = &T[J[k].t];
        const struct ggml_type_traits *tr = ggml_get_type_traits(t->kind);
        int64_t c = J[k].c, n = t->values - c * CHUNK;
        if (n > CHUNK) n = CHUNK;
        const uint8_t *src = t->data + c * CHUNK / tr->blck_size * tr->type_size;
        if (tr->to_float) tr->to_float(src, out, n); else memcpy(out, src, n * 4);   // (F32 has none)
        uint64_t h = SEED;
        for (int64_t i = 0; i < n; i++) { uint32_t w; memcpy(&w, &out[i], 4); h = mix(h, w); }
        t->sums[c] = h;
    }
    free(out);
    return NULL;
}

int main(int argc, char **argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 8;
    const char *show = argc > 4 ? argv[2] : NULL;
    char line[4096], path[2048], last[2048] = "";
    const uint8_t *map = NULL;
    int cap = 4096; T = malloc(cap * sizeof *T);
    while (fgets(line, sizeof line, stdin)) {
        int idx; long long values, at, bytes; struct tensor *t = &T[NT];
        if (sscanf(line, "%d\t%127[^\t]\t%d\t%lld\t%2047[^\t]\t%lld\t%lld", &idx, t->name, &t->kind, &values, path, &at, &bytes) != 7) { fprintf(stderr, "bad line: %s", line); return 1; }
        if (strcmp(path, last)) {
            int fd = open(path, O_RDONLY); struct stat st;
            if (fd < 0 || fstat(fd, &st)) { perror(path); return 1; }
            map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (map == MAP_FAILED) { perror("mmap"); return 1; }
            strcpy(last, path);
        }
        const struct ggml_type_traits *tr = ggml_get_type_traits(t->kind);
        if (values % tr->blck_size || values / tr->blck_size * (long long)tr->type_size != bytes) { fprintf(stderr, "%s: the library counts %lld bytes, the list %lld\n", t->name, values / tr->blck_size * (long long)tr->type_size, bytes); return 1; }
        t->values = values; t->data = map + at; t->bytes = bytes; t->chunks = (values + CHUNK - 1) / CHUNK; t->sums = calloc(t->chunks, 8);
        NJ += t->chunks; NT++;
    }
    if (show) {   // some of one tensor's numbers, as `fnref show` prints them
        long long first = atoll(argv[3]), count = atoll(argv[4]);
        for (int i = 0; i < NT; i++) if (!strcmp(T[i].name, show)) {
            const struct ggml_type_traits *tr = ggml_get_type_traits(T[i].kind);
            if (first > T[i].values) first = T[i].values;
            long long b0 = first / tr->blck_size, b1 = (first + count + tr->blck_size - 1) / tr->blck_size;
            if (b1 > T[i].values / tr->blck_size) b1 = T[i].values / tr->blck_size;
            float *out = malloc((b1 - b0) * tr->blck_size * 4);
            if (tr->to_float) tr->to_float(T[i].data + b0 * tr->type_size, out, (b1 - b0) * tr->blck_size); else memcpy(out, T[i].data + b0 * 4, (b1 - b0) * 4);
            for (long long k = first; k < first + count && k < T[i].values; k++) { uint32_t w; memcpy(&w, &out[k - b0 * tr->blck_size], 4); printf("%lld\t%08x\t%e\n", k, w, out[k - b0 * tr->blck_size]); }
        }
        return 0;
    }
    J = malloc(NJ * sizeof *J); int64_t k = 0;
    for (int i = 0; i < NT; i++) for (int64_t c = 0; c < T[i].chunks; c++) { J[k].t = i; J[k].c = c; k++; }
    pthread_t th[64]; if (threads > 64) threads = 64;
    for (int i = 0; i < threads; i++) pthread_create(&th[i], NULL, run, NULL);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < NT; i++) {
        uint64_t all = SEED;
        for (int64_t c = 0; c < T[i].chunks; c++) { all = mix(mix(all, (uint32_t)T[i].sums[c]), (uint32_t)(T[i].sums[c] >> 32)); }
        printf("%s\t%s\t%lld\t%016llx\n", T[i].name, ggml_get_type_traits(T[i].kind)->type_name, (long long)T[i].values, (unsigned long long)all);
    }
    return 0;
}
