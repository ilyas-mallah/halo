#ifndef NATIVE_BPE_H
#define NATIVE_BPE_H
/* What the units of the encoder share: the model's tables, the class bits and the hash helpers. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Class bits in CLASSES order (native_bpe_classes.py). */
enum { LETTER = 1, NUMBER = 2, SPACE = 4, UPPERS = 8, LOWERS = 16, NEWLINE = 32 };

typedef struct {
    uint64_t key;
    int32_t rank, id;
} Merge;

typedef struct {
    uint32_t hash, length, offset;
    int32_t id;
} Word;

enum { MAX_PIECE = 384 };
typedef struct {
    int32_t id, prev, next; /* prev and next are -1 at the ends */
    int32_t rank, joined;   /* rank and result of the merge with the next symbol, rank INT32_MAX when none */
} Symbol;

typedef struct {
    int32_t byte_ids[256];
    const uint8_t *classes;
    Merge *merges;
    size_t merge_mask;
    struct Pair {
        int32_t rank, joined; /* the merge of two byte tokens: rank INT32_MAX when there is none */
    } *byte_pairs;            /* 65536 entries, by the two bytes */
    int merge_shift; /* 64 - log2 of the merge table's size: the table slot is the top bits of one multiply */
    Word *words; /* whole piece lookup, only when the model skips merges for known words */
    size_t word_mask;
    const uint8_t *spellings;
    uint8_t added_first[256];
    uint8_t first_bytes[4]; /* the distinct first bytes of the added tokens, repeated to four; first_count 0 when over four */
    int first_count;
    const int32_t *added_single;
    const uint32_t *added_buckets; /* ADDED_BUCKETS (65537, native_bpe_tables.py) spelling indices */
    const uint32_t *added_offsets; /* spelling of token i is added_text[added_offsets[i] .. added_offsets[i + 1]] */
    const int32_t *added_ids;
    const uint8_t *added_text;
    int ascii_runs; /* ASCII upper and lowercase runs can be skipped. */
} Model;

static inline size_t table_size(size_t count) {
    size_t size = 16;
    while (size < 2 * count)
        size *= 2;
    return size;
}
static inline uint32_t hash_bytes(const uint8_t *text, size_t length) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < length; ++i)
        hash = (hash ^ text[i]) * 16777619u;
    return hash;
}
static inline uint64_t pair_key(int32_t left, int32_t right) { return (uint64_t)(uint32_t)left << 32 | (uint32_t)right; }
static inline size_t mix(uint64_t key) {
    key ^= key >> 31;
    key *= UINT64_C(0x9e3779b97f4a7c15);
    return (size_t)(key ^ key >> 29);
}

static inline size_t merge_slot(const Model *model, uint64_t key) {
    return (size_t)((key * UINT64_C(0x9e3779b97f4a7c15)) >> model->merge_shift);
}
static inline uint64_t load64(const uint8_t *at) {
    uint64_t value;
    memcpy(&value, at, 8);
    return value;
}

/* A piece of 1 to 16 bytes as two words. Under eight bytes it is the bytes themselves in the low end of the first word, the
   second word zero: one masked load when room, the bytes readable from text on, is eight or more, a byte copy when not.
   From eight bytes it is the first and the last eight bytes, two loads that stay inside the piece. Two pieces of one length
   have equal words exactly when they are equal. */
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "native_bpe.c reads pieces as little endian words"
#endif
enum { SHORT_PIECE = 16 };
static inline void short_key(const uint8_t *text, size_t n, size_t room, uint64_t key[2]) {
    if (n >= 8) {
        key[0] = load64(text);
        key[1] = load64(text + n - 8);
        return;
    }
    uint64_t word = 0;
    if (room >= 8)
        word = load64(text) & (~UINT64_C(0) >> (64 - 8 * n));
    else
        memcpy(&word, text, n);
    key[0] = word;
    key[1] = 0;
}
static inline uint64_t key_hash(const uint64_t key[2], size_t n) {
    return mix(key[0] ^ (key[1] + n) * UINT64_C(0x9e3779b97f4a7c15));
}
/* The hash of a spelling over 16 bytes, eight bytes a step. */
static inline uint64_t long_hash(const uint8_t *text, size_t n) {
    uint64_t hash = n * UINT64_C(0xc2b2ae3d27d4eb4f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        hash = mix(hash ^ load64(text + i));
    return mix(hash ^ load64(text + n - 8));
}
/* The 64 bit hash of a spelling: the low half tags a word, the high half places it. */
static inline uint64_t piece_hash(const uint8_t *text, size_t n) {
    if (n > SHORT_PIECE)
        return long_hash(text, n);
    uint64_t key[2];
    short_key(text, n, 0, key);
    return key_hash(key, n);
}

Model *native_bpe_open(const void *const *t, const int64_t *n, const uint8_t *classes);
void native_bpe_free(Model *model);
#endif
