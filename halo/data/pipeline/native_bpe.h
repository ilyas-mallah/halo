#ifndef NATIVE_BPE_H
#define NATIVE_BPE_H
/* What the units of the encoder share: the model's tables, the class bits and the hash helpers. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Class bits in CLASSES order (native_bpe_classes.py), NFC_STOP last. */
enum { LETTER = 1, NUMBER = 2, SPACE = 4, UPPERS = 8, LOWERS = 16, NEWLINE = 32, NFC_STOP = 64 };
enum { CASED_WORDS = 0, LETTER_RUNS = 1, SENTENCEPIECE = 2 }; /* as in native_bpe_tables.py */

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
    Word *words; /* whole piece lookup, only when the model skips merges for known words */
    size_t word_mask;
    const uint8_t *spellings;
    uint8_t added_first[256];
    const int32_t *added_single;
    const uint32_t *added_buckets; /* ADDED_BUCKETS (65537, native_bpe_tables.py) spelling indices */
    const uint32_t *added_offsets; /* spelling of token i is added_text[added_offsets[i] .. added_offsets[i + 1]] */
    const int32_t *added_ids;
    const uint8_t *added_text;
    int style, contractions, max_digits;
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

Model *native_bpe_open(const void *const *t, const int64_t *n, const uint8_t *classes);
void native_bpe_free(Model *model);
#endif
