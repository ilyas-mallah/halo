#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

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
    int style, contractions, max_digits;
    int ascii_runs; /* a to z are only LOWERS and A to Z only UPPERS among the ASCII classes: runs of them can be skipped */
} Model;

static size_t table_size(size_t count) {
    size_t size = 16;
    while (size < 2 * count)
        size *= 2;
    return size;
}
static uint32_t hash_bytes(const uint8_t *text, size_t length) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < length; ++i)
        hash = (hash ^ text[i]) * 16777619u;
    return hash;
}
static uint64_t pair_key(int32_t left, int32_t right) { return (uint64_t)(uint32_t)left << 32 | (uint32_t)right; }
static size_t mix(uint64_t key) {
    key ^= key >> 31;
    key *= UINT64_C(0x9e3779b97f4a7c15);
    return (size_t)(key ^ key >> 29);
}
static size_t merge_slot(const Model *model, uint64_t key) {
    return (size_t)((key * UINT64_C(0x9e3779b97f4a7c15)) >> model->merge_shift);
}
static uint64_t load64(const uint8_t *at) {
    uint64_t value;
    memcpy(&value, at, 8);
    return value;
}
static uint32_t load32(const uint8_t *at) {
    uint32_t value;
    memcpy(&value, at, 4);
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
static void short_key(const uint8_t *text, size_t n, size_t room, uint64_t key[2]) {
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
static uint64_t key_hash(const uint64_t key[2], size_t n) {
    return mix(key[0] ^ (key[1] + n) * UINT64_C(0x9e3779b97f4a7c15));
}
/* The hash of a spelling over 16 bytes, eight bytes a step. */
static uint64_t long_hash(const uint8_t *text, size_t n) {
    uint64_t hash = n * UINT64_C(0xc2b2ae3d27d4eb4f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        hash = mix(hash ^ load64(text + i));
    return mix(hash ^ load64(text + n - 8));
}
/* The 64 bit hash of a spelling: the low half tags a word, the high half places it. */
static uint64_t piece_hash(const uint8_t *text, size_t n) {
    if (n > SHORT_PIECE)
        return long_hash(text, n);
    uint64_t key[2];
    short_key(text, n, 0, key);
    return key_hash(key, n);
}

void native_bpe_free(Model *model) {
    free(model->byte_pairs);
    free(model->merges);
    free(model->words);
    free(model);
}
enum { BYTE_IDS, MERGES, SPELLINGS, WORD_OFFSETS, WORD_IDS, ADDED_TEXT, ADDED_OFFSETS, ADDED_IDS, BUCKETS, SINGLE };
enum { MERGE_COUNT, WORD_COUNT, ADDED_COUNT, STYLE, CONTRACTIONS, MAX_DIGITS };

Model *native_bpe_open(const void *const *t, const int64_t *n, const uint8_t *classes) {
    Model *model = calloc(1, sizeof(*model));
    if (!model)
        return NULL;
    const int32_t *merges = t[MERGES], *word_ids = t[WORD_IDS];
    const uint32_t *word_offsets = t[WORD_OFFSETS];
    *model = (Model){.classes = classes, .style = (int)n[STYLE], .contractions = (int)n[CONTRACTIONS],
                     .max_digits = (int)n[MAX_DIGITS], .spellings = t[SPELLINGS], .added_single = t[SINGLE],
                     .added_buckets = t[BUCKETS], .added_offsets = t[ADDED_OFFSETS],
                     .added_ids = t[ADDED_IDS], .added_text = t[ADDED_TEXT]};
    memcpy(model->byte_ids, t[BYTE_IDS], sizeof(model->byte_ids));
    model->ascii_runs = 1;
    for (unsigned c = 0; c < 0x80; ++c) {
        unsigned want = c >= 'A' && c <= 'Z' ? UPPERS : c >= 'a' && c <= 'z' ? LOWERS : 0;
        model->ascii_runs &= (classes[c] & (UPPERS | LOWERS)) == want;
    }
    size_t merge_size = table_size((size_t)n[MERGE_COUNT]);
    model->merge_mask = merge_size - 1;
    model->merge_shift = 64 - __builtin_ctzll(merge_size);
    model->merges = malloc(merge_size * sizeof(Merge));
    if (!model->merges)
        goto fail;
    for (int64_t i = 0; i < n[ADDED_COUNT]; ++i)
        model->added_first[model->added_text[model->added_offsets[i]]] = 1;
    for (int byte = 0; byte < 256; ++byte) {
        if (!model->added_first[byte])
            continue;
        if (model->first_count == 4) {
            model->first_count = 0;
            break;
        }
        model->first_bytes[model->first_count++] = (uint8_t)byte;
    }
    for (int i = model->first_count; model->first_count && i < 4; ++i)
        model->first_bytes[i] = model->first_bytes[0];
    memset(model->merges, -1, merge_size * sizeof(Merge)); /* rank -1 marks a free slot */
    for (int64_t rank = 0; rank < n[MERGE_COUNT]; ++rank) {
        uint64_t key = pair_key(merges[3 * rank], merges[3 * rank + 1]);
        size_t slot = merge_slot(model, key);
        while (model->merges[slot].rank >= 0 && model->merges[slot].key != key)
            slot = (slot + 1) & model->merge_mask;
        model->merges[slot] = (Merge){key, (int32_t)rank, merges[3 * rank + 2]}; /* a repeated pair: its last rank */
    }
    model->byte_pairs = calloc(65536, sizeof(*model->byte_pairs));
    if (!model->byte_pairs)
        goto fail;
    for (unsigned pair = 0; pair < 65536; ++pair) {
        uint64_t key = pair_key(model->byte_ids[pair >> 8], model->byte_ids[pair & 255]);
        model->byte_pairs[pair].rank = INT32_MAX;
        for (size_t slot = merge_slot(model, key); model->merges[slot].rank >= 0; slot = (slot + 1) & model->merge_mask)
            if (model->merges[slot].key == key) {
                model->byte_pairs[pair].rank = model->merges[slot].rank;
                model->byte_pairs[pair].joined = model->merges[slot].id;
                break;
            }
    }
    if (n[WORD_COUNT]) {
        size_t word_size = table_size((size_t)n[WORD_COUNT]);
        model->word_mask = word_size - 1;
        model->words = calloc(word_size, sizeof(Word));
        if (!model->words)
            goto fail;
        for (int64_t i = 0; i < n[WORD_COUNT]; ++i) {
            uint32_t start = word_offsets[i], length = word_offsets[i + 1] - start;
            uint64_t hash = piece_hash(model->spellings + start, length);
            size_t slot = (hash >> 32) & model->word_mask;
            while (model->words[slot].length)
                slot = (slot + 1) & model->word_mask;
            model->words[slot] = (Word){(uint32_t)hash, length, start, word_ids[i]};
        }
    }
    return model;
fail:
    native_bpe_free(model);
    return NULL;
}

/* The id of the vocabulary entry spelled text, else -1. hash is piece_hash(text, length), key the words of a spelling of
   up to 16 bytes. */
static int32_t whole_word(const Model *model, const uint8_t *text, size_t length, uint64_t hash, const uint64_t *key) {
    for (size_t slot = (hash >> 32) & model->word_mask;; slot = (slot + 1) & model->word_mask) {
        const Word *word = &model->words[slot];
        if (!word->length)
            return -1;
        if (word->hash != (uint32_t)hash || word->length != length)
            continue;
        const uint8_t *spelling = model->spellings + word->offset;
        if (key) {
            uint64_t own[2];
            short_key(spelling, length, 0, own);
            if (own[0] == key[0] && own[1] == key[1])
                return word->id;
        } else if (!memcmp(spelling, text, length)) {
            return word->id;
        }
    }
}
/* whole_word of a spelling the caller holds no key of. */
static int32_t whole_word_of(const Model *model, const uint8_t *text, size_t length) {
    uint64_t key[2];
    if (length > SHORT_PIECE)
        return whole_word(model, text, length, long_hash(text, length), NULL);
    short_key(text, length, 0, key);
    return whole_word(model, text, length, key_hash(key, length), key);
}

static void link(const Model *model, Symbol *symbol, const Symbol *symbols) {
    symbol->rank = INT32_MAX;
    if (symbol->next < 0)
        return;
    uint64_t key = pair_key(symbol->id, symbols[symbol->next].id);
    for (size_t slot = merge_slot(model, key);; slot = (slot + 1) & model->merge_mask) {
        const Merge *merge = &model->merges[slot];
        if (merge->rank < 0)
            return;
        if (merge->key == key) {
            symbol->rank = merge->rank;
            symbol->joined = merge->id;
            return;
        }
    }
}

static void merge_at(const Model *model, Symbol *symbols, int32_t at) {
    Symbol *left = &symbols[at];
    int32_t gone = left->next;
    left->id = left->joined;
    left->next = symbols[gone].next;
    if (left->next >= 0)
        symbols[left->next].prev = at;
    link(model, left, symbols);
    if (left->prev >= 0)
        link(model, &symbols[left->prev], symbols);
}

/* Run the merges over linked symbols, lowest rank first, leftmost among equal ranks. */
static int merge_symbols(const Model *model, Symbol *symbols, int32_t *out) {
    for (;;) {
        int32_t best = -1, rank = INT32_MAX;
        for (int32_t i = 0; i >= 0; i = symbols[i].next)
            if (symbols[i].rank < rank)
                rank = symbols[best = i].rank;
        if (best < 0)
            break;
        merge_at(model, symbols, best);
    }
    int count = 0;
    for (int32_t i = 0; i >= 0; i = symbols[i].next)
        out[count++] = symbols[i].id;
    return count;
}

/* One symbol per byte, merged lowest rank first, leftmost among equal ranks. */
static int merge_piece(const Model *model, Symbol *symbols, const uint8_t *text, size_t n, int32_t *out) {
    if (n > MAX_PIECE)
        return -1;
    for (size_t i = 0; i < n; ++i)
        symbols[i] = (Symbol){.id = model->byte_ids[text[i]], .prev = (int32_t)i - 1, .next = i + 1 < n ? (int32_t)i + 1 : -1,
                              .rank = INT32_MAX};
    for (size_t i = 0; i + 1 < n; ++i) { /* the links between byte tokens are in a table of every pair of bytes */
        const struct Pair *pair = &model->byte_pairs[text[i] << 8 | text[i + 1]];
        symbols[i].rank = pair->rank;
        symbols[i].joined = pair->joined;
    }
    return merge_symbols(model, symbols, out);
}

/* One symbol per vocabulary character, one per UTF-8 byte of a character absent from the vocabulary (byte fallback).
   Every space is one U+2581 marker; the merge step then joins markers ("▁▁") and the following word as the model says. */
static int sentencepiece_piece(const Model *model, Symbol *symbols, const uint8_t *text, size_t n, int32_t *out) {
    if (n > MAX_PIECE)
        return -1;
    static const uint8_t marker[3] = {0xe2, 0x96, 0x81};
    int32_t marker_id = model->words ? whole_word_of(model, marker, 3) : -1;
    size_t count = 0, i = 0;
    while (i < n) {
        if (text[i] == ' ') {
            symbols[count++].id = marker_id;
            ++i;
            continue;
        }
        unsigned c = text[i];
        size_t width = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
        if (!width || i + width > n) {
            symbols[count++].id = model->byte_ids[text[i++]];
            continue;
        }
        int32_t id = model->words ? whole_word_of(model, text + i, width) : -1;
        if (id >= 0) {
            symbols[count++].id = id;
        } else {
            for (size_t j = 0; j < width; ++j)
                symbols[count++].id = model->byte_ids[text[i + j]];
        }
        i += width;
    }
    for (size_t j = 0; j < count; ++j) {
        symbols[j].prev = (int32_t)j - 1;
        symbols[j].next = j + 1 < count ? (int32_t)j + 1 : -1;
    }
    for (size_t j = 0; j < count; ++j)
        link(model, &symbols[j], symbols);
    return count ? merge_symbols(model, symbols, out) : 0;
}

/* A worker's own state: the merge symbols and a two way cache of short pieces and their ids. A slot holds the piece's
   bytes, zero padded, and its length, compared whole, so a hit returns what the merge returned; a collision evicts. */
enum { CACHE_SET_BITS = 15, CACHE_SETS = 1 << CACHE_SET_BITS, CACHE_BYTES = 16, CACHE_IDS = 3 };
typedef struct {
    uint64_t text[2];
    uint8_t length, count; /* length 0 marks an empty slot */
    int32_t ids[CACHE_IDS];
} CacheSlot;
typedef struct {
    Symbol symbols[MAX_PIECE];
    CacheSlot cache[2 * CACHE_SETS];
} Scratch;

/* The set of the cache a piece falls in, from the top bits of one multiplicative hash of its words. */
static size_t cache_set(const uint64_t key[2]) {
    return (size_t)(((key[0] ^ key[1] * UINT64_C(0x9e3779b97f4a7c15)) * UINT64_C(0xff51afd7ed558ccd)) >> (64 - CACHE_SET_BITS));
}

/* The ids of a piece the cache does not hold, from the vocabulary or the merges, then into the cache when they are three
   or fewer. Out of line: a piece the cache holds, which is most of them, does not reach it. */
__attribute__((noinline)) static int encode_miss(const Model *model, Scratch *scratch, const uint8_t *text, size_t n,
                                                 const uint64_t key[2], CacheSlot *set, int32_t *out) {
    int count = 1;
    if (model->style == SENTENCEPIECE)
        count = sentencepiece_piece(model, scratch->symbols, text, n, out);
    else if (!model->words ||
             (out[0] = n <= CACHE_BYTES ? whole_word(model, text, n, key_hash(key, n), key) : whole_word_of(model, text, n)) < 0)
        count = merge_piece(model, scratch->symbols, text, n, out);
    if (set && count > 0 && count <= CACHE_IDS) {
        set[1] = set[0];
        set[0] = (CacheSlot){.text = {key[0], key[1]}, .length = (uint8_t)n, .count = (uint8_t)count};
        memcpy(set[0].ids, out, (size_t)count * sizeof(int32_t));
    }
    return count;
}

/* room is the number of bytes readable from text on, the rest of the row. */
__attribute__((always_inline)) static inline int encode_piece(const Model *model, Scratch *scratch, const uint8_t *text,
                                                              size_t n, size_t room, int32_t *out) {
    if (n == 1 && model->style != SENTENCEPIECE) {
        out[0] = model->byte_ids[text[0]];
        return 1;
    }
    CacheSlot *set = NULL;
    uint64_t key[2] = {0, 0};
    if (n <= CACHE_BYTES) {
        short_key(text, n, room, key);
        set = &scratch->cache[2 * cache_set(key)];
        for (int way = 0; way < 2; ++way) {
            CacheSlot *slot = &set[way];
            if (slot->text[0] == key[0] && slot->text[1] == key[1] && slot->length == n) {
                int count = slot->count;
                if (count == 1)
                    out[0] = slot->ids[0];
                else
                    memcpy(out, slot->ids, (size_t)count * sizeof(int32_t));
                if (way) { /* the latest hit leads its set */
                    CacheSlot hit = set[1];
                    set[1] = set[0];
                    set[0] = hit;
                }
                return count;
            }
        }
    }
    return encode_miss(model, scratch, text, n, key, set, out);
}

static unsigned class_at(const Model *model, const uint8_t *at, const uint8_t *end, const uint8_t **next) {
    if (at >= end) {
        *next = at;
        return 0;
    }
    unsigned first = at[0];
    if (first < 0x80) {
        *next = at + 1;
        return model->classes[first];
    }
    size_t width = first >= 0xc2 && first < 0xe0 ? 2 : first >= 0xe0 && first < 0xf0 ? 3 : first >= 0xf0 && first < 0xf5 ? 4 : 0;
    if (!width || (size_t)(end - at) < width)
        goto invalid;
    uint32_t cp = first & (0x7f >> width);
    for (size_t i = 1; i < width; ++i) {
        if ((at[i] & 0xc0) != 0x80)
            goto invalid;
        cp = cp << 6 | (at[i] & 0x3f);
    }
    *next = at + width;
    return cp < 0x110000 ? model->classes[cp] : 0;
invalid:
    *next = at + 1;
    return 0;
}

typedef struct {
    const uint8_t *lower; /* end of uppers* lowers+, or the start when that fails */
    const uint8_t *upper; /* end of the uppers run */
} Letters;

/* The first byte at or after at outside low to high. Sixteen bytes at a time with SSE2. */
static const uint8_t *skip_range(const uint8_t *at, const uint8_t *end, uint8_t low, uint8_t high) {
#ifdef __SSE2__
    const __m128i below = _mm_set1_epi8((char)(low - 1)), above = _mm_set1_epi8((char)(high + 1));
    for (; end - at >= 16; at += 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)at);
        unsigned mask = (unsigned)_mm_movemask_epi8(_mm_and_si128(_mm_cmpgt_epi8(v, below), _mm_cmplt_epi8(v, above)));
        if (mask != 0xffff)
            return at + __builtin_ctz(~mask);
    }
#endif
    while (at < end && *at >= low && *at <= high)
        ++at;
    return at;
}

static Letters letters(const Model *model, const uint8_t *at, const uint8_t *end) {
    const uint8_t *last_both = at, *next;
    unsigned cls = class_at(model, at, end, &next);
    while (cls & UPPERS) {
        if (model->ascii_runs && *at < 0x80) { /* A to Z, which are not LOWERS */
            at = skip_range(at, end, 'A', 'Z');
            cls = class_at(model, at, end, &next);
            continue;
        }
        at = next;
        if (cls & LOWERS)
            last_both = at;
        cls = class_at(model, at, end, &next);
    }
    Letters found = {last_both, at};
    if (cls & LOWERS) {
        while (cls & LOWERS) {
            at = model->ascii_runs && *at < 0x80 ? skip_range(at, end, 'a', 'z') : next;
            cls = class_at(model, at, end, &next);
        }
        found.lower = at;
    }
    return found;
}

/* End of 's 't 're 've 'm 'll 'd in any case at at, else at. */
static const uint8_t *apostrophe(const uint8_t *at, const uint8_t *end) {
    if (end - at < 2 || at[0] != '\'')
        return at;
    unsigned c = at[1] | 0x20;
    if (c == 's' || c == 't' || c == 'm' || c == 'd')
        return at + 2;
    if (end - at >= 3) {
        unsigned d = at[2] | 0x20;
        if ((c == 'r' && d == 'e') || (c == 'v' && d == 'e') || (c == 'l' && d == 'l'))
            return at + 3;
        if (at[1] == 0xc5 && at[2] == 0xbf) /* U+017F folds to s */
            return at + 3;
    }
    return at;
}

/* The ASCII letters of letters(): end of uppers* lowers+ (or the start p when that fails) and end of the uppers run.
   0 when a byte over 0x7f follows a run, which only the class table can place. */
static int letters_ascii(const uint8_t *p, const uint8_t *end, const uint8_t **lower, const uint8_t **upper) {
    const uint8_t *u = p;
    if (p < end && *p >= 'A' && *p <= 'Z')
        u = p + 1 < end && p[1] >= 'a' && p[1] <= 'z' ? p + 1 : skip_range(p, end, 'A', 'Z'); /* one capital, the usual case */
    if (u < end && *u >= 0x80)
        return 0;
    *upper = u;
    *lower = p;
    if (u < end && *u >= 'a' && *u <= 'z') {
        const uint8_t *l = skip_range(u, end, 'a', 'z');
        if (l < end && *l >= 0x80)
            return 0;
        *lower = l;
    }
    return 1;
}

/* piece_end for the CASED_WORDS grammar when start and every byte that decides the piece are ASCII, NULL when one is not
   (then piece_end reads the piece again with the class table). The same steps as piece_end, on the ASCII classes. */
static const uint8_t *piece_end_ascii(const Model *model, const uint8_t *start, const uint8_t *end) {
    const uint8_t *classes = model->classes, *after = start + 1;
    /* The two commonest pieces first: a run of lowercase letters, and a space or a mark before one. Each is what the steps
       below give, without the work of the cases it is not. */
    const uint8_t *word = start;
    if (*start == ' ' && after < end && *after >= 'a' && *after <= 'z')
        word = after;
    else if (!(*start >= 'a' && *start <= 'z'))
        word = NULL;
    if (word) {
        const uint8_t *at = skip_range(word, end, 'a', 'z');
        if (at < end && *at >= 0x80)
            return NULL;
        return model->contractions ? apostrophe(at, end) : at;
    }
    /* A capital and lowercase letters, with or without the space before it. */
    const uint8_t *capital = *start == ' ' ? after : start;
    if (capital + 1 < end && *capital >= 'A' && *capital <= 'Z' && capital[1] >= 'a' && capital[1] <= 'z') {
        const uint8_t *at = skip_range(capital + 1, end, 'a', 'z');
        if (at < end && *at >= 0x80)
            return NULL;
        return model->contractions ? apostrophe(at, end) : at;
    }
    unsigned first = classes[*start];
    if (!(first & (SPACE | LETTER | NUMBER)) && after < end && *after == ' ')
        return after; /* one mark before a space: the run of marks ends there and no newline or slash follows */
    int lead = !(first & (LETTER | NUMBER | NEWLINE));
    if (lead || (first & LETTER)) {
        const uint8_t *led_lower = after, *led_upper = after;
        if (lead && !letters_ascii(after, end, &led_lower, &led_upper))
            return NULL;
        const uint8_t *at = led_lower;
        if (at == after) {
            const uint8_t *bare_lower = start, *bare_upper = start;
            if ((first & (UPPERS | LOWERS)) && !letters_ascii(start, end, &bare_lower, &bare_upper))
                return NULL;
            at = bare_lower > start ? bare_lower : (led_upper > after ? led_upper : bare_upper);
        }
        if (at > start)
            return model->contractions ? apostrophe(at, end) : at;
    }
    if (first & NUMBER) {
        const uint8_t *at = after;
        for (int i = 1; i < model->max_digits && at < end; ++i) {
            if (*at >= 0x80)
                return NULL;
            if (!(classes[*at] & NUMBER))
                break;
            ++at;
        }
        return at;
    }
    const uint8_t *symbols = *start == ' ' ? after : start, *at = symbols;
    for (; at < end; ++at) {
        if (*at >= 0x80)
            return NULL;
        if (classes[*at] & (SPACE | LETTER | NUMBER))
            break;
    }
    if (at > symbols) {
        while (at < end && (*at == '\r' || *at == '\n' || *at == '/'))
            ++at;
        return at;
    }
    const uint8_t *newline = first & NEWLINE ? after : NULL, *last = start;
    for (at = after; at < end; ++at) {
        if (*at >= 0x80)
            return NULL;
        unsigned cls = classes[*at];
        if (!(cls & SPACE))
            break;
        last = at;
        if (cls & NEWLINE)
            newline = at + 1;
    }
    if (newline)
        return newline;
    return at == end || last == start ? at : last;
}

static const uint8_t *piece_end(const Model *model, const uint8_t *start, const uint8_t *end) {
    if (model->style == SENTENCEPIECE) { /* A literal U+2581 extends a space run. Keep the > </ merge together. */
        const uint8_t *at = start + 1;
        while (at < end && !(*at == ' ' && at[-1] != ' ' &&
               !(at[-1] == 0x81 && at - start >= 3 && at[-2] == 0x96 && at[-3] == 0xe2) &&
               !(at[-1] == '>' && end - at > 2 && at[1] == '<' && at[2] == '/')))
            ++at;
        return at;
    }
    const uint8_t *after;
    unsigned first = class_at(model, start, end, &after);
    int lead = !(first & (LETTER | NUMBER | NEWLINE));
    if (model->style == LETTER_RUNS) {
        const uint8_t *at = apostrophe(start, end), *next;
        if (at > start)
            return at;
        at = lead && (class_at(model, after, end, &next) & LETTER) ? after : start;
        if (at > start || (first & LETTER)) {
            while (class_at(model, at, end, &next) & LETTER)
                at = next;
            return at;
        }
    } else if (lead || (first & LETTER)) {
        Letters led = lead ? letters(model, after, end) : (Letters){after, after};
        const uint8_t *at = led.lower;
        if (at == after) {
            Letters bare = first & (UPPERS | LOWERS) ? letters(model, start, end) : (Letters){start, start};
            at = bare.lower > start ? bare.lower : (led.upper > after ? led.upper : bare.upper);
        }
        if (at > start)
            return model->contractions ? apostrophe(at, end) : at;
    }
    if (first & NUMBER) {
        const uint8_t *at = after, *next;
        for (int i = 1; i < model->max_digits && (class_at(model, at, end, &next) & NUMBER); ++i)
            at = next;
        return at;
    }
    const uint8_t *symbols = *start == ' ' ? after : start, *at = symbols, *next;
    while (at < end && !(class_at(model, at, end, &next) & (SPACE | LETTER | NUMBER)))
        at = next;
    if (at > symbols) {
        while (at < end && (*at == '\r' || *at == '\n' || (*at == '/' && model->style == CASED_WORDS)))
            ++at;
        return at;
    }
    const uint8_t *newline = first & NEWLINE ? after : NULL, *last = start;
    at = after;
    for (unsigned cls; at < end && ((cls = class_at(model, at, end, &next)) & SPACE); at = next) {
        last = at;
        if (cls & NEWLINE)
            newline = next;
    }
    if (newline)
        return newline;
    return at == end || last == start ? at : last;
}
/* The first byte at or after at that begins an added token, or end. Sixteen bytes at a time when the added tokens
   begin with four distinct bytes or fewer, one table lookup per byte otherwise. */
static const uint8_t *scan_first(const Model *model, const uint8_t *at, const uint8_t *end) {
#ifdef __SSE2__
    if (model->first_count) {
        const __m128i a = _mm_set1_epi8((char)model->first_bytes[0]), b = _mm_set1_epi8((char)model->first_bytes[1]),
                      c = _mm_set1_epi8((char)model->first_bytes[2]), d = _mm_set1_epi8((char)model->first_bytes[3]);
        for (; end - at >= 16; at += 16) {
            __m128i v = _mm_loadu_si128((const __m128i *)at);
            __m128i hit = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, a), _mm_cmpeq_epi8(v, b)),
                                       _mm_or_si128(_mm_cmpeq_epi8(v, c), _mm_cmpeq_epi8(v, d)));
            int mask = _mm_movemask_epi8(hit);
            if (mask)
                return at + __builtin_ctz((unsigned)mask);
        }
    }
#endif
    while (at < end && !model->added_first[*at])
        ++at;
    return at;
}

static const uint8_t *next_added(const Model *model, const uint8_t *at, const uint8_t *end, const uint8_t **stop,
                                 int32_t *id) {
    for (; (at = scan_first(model, at, end)) < end; ++at) {
        if (end - at >= 2) {
            unsigned bucket = at[0] << 8 | at[1];
            uint32_t limit = model->added_buckets[bucket + 1];
            for (uint32_t token = model->added_buckets[bucket]; token < limit; ++token) {
                uint32_t offset = model->added_offsets[token], length = model->added_offsets[token + 1] - offset;
                if ((size_t)(end - at) >= length && !memcmp(model->added_text + offset, at, length)) {
                    *stop = at + length;
                    *id = model->added_ids[token];
                    return at;
                }
            }
        }
        if (model->added_single[*at] >= 0) {
            *stop = at + 1;
            *id = model->added_single[*at];
            return at;
        }
    }
    return end;
}

static int needs_nfc(const Model *model, const uint8_t *at, const uint8_t *end) {
    for (const uint8_t *next; at < end; at = next) {
        if (*at < 0x80)
            next = at + 1;
        else if (class_at(model, at, end, &next) & NFC_STOP)
            return 1;
    }
    return 0;
}

static int is_valid(const uint8_t *valid, size_t row) {
    return !valid || (valid[row / 8] >> (row % 8) & 1);
}

void native_bpe_nfc_rows(const Model *model, const int32_t *offsets, const uint8_t *text, const uint8_t *valid,
                         int64_t count, uint8_t *marks) {
    for (int64_t row = 0; row < count; ++row)
        marks[row] = is_valid(valid, row) && offsets[row] != offsets[row + 1]
            && needs_nfc(model, text + offsets[row], text + offsets[row + 1]);
}

/* The output has room for one id per byte and EOS. A negative length sends the row to stock. */
static int32_t encode_row(const Model *model, Scratch *scratch, const uint8_t *at, const uint8_t *end,
                          int64_t cap, int32_t eos, int32_t *out) {
    int64_t length = 0;
    const int ascii = model->style == CASED_WORDS && model->ascii_runs; /* once a row, not once a piece */
    while (at < end && length < cap) {
        const uint8_t *stop = end;
        int32_t id = -1;
        const uint8_t *until = next_added(model, at, end, &stop, &id);
        while (at < until && length < cap) {
            const uint8_t *next = ascii && *at < 0x80 ? piece_end_ascii(model, at, until) : NULL;
            if (!next)
                next = piece_end(model, at, until);
            int n = encode_piece(model, scratch, at, (size_t)(next - at), (size_t)(end - at), out + length);
            if (n < 0)
                return -1;
            length += n;
            at = next;
        }
        if (until < end && length < cap) {
            out[length++] = id;
            at = stop;
        }
    }
    if (length > cap)
        length = cap;
    if (eos >= 0)
        out[length++] = eos;
    return (int32_t)length;
}

/* Returns the ids written, or -1 when the scratch cannot be allocated. */
int64_t native_bpe_encode(const Model *model, const int32_t *offsets, const uint8_t *text, const uint8_t *valid,
                          size_t count, int64_t cap, int32_t eos, int32_t rejection, int32_t *lengths, int32_t *out) {
    Scratch *scratch = calloc(1, sizeof(Scratch));
    if (!scratch)
        return -1;
    int64_t total = 0;
    if (cap < 0)
        cap = 0;
    for (size_t row = 0; row < count; ++row) {
        int32_t length = 0;
        if (!is_valid(valid, row)) {
            if (rejection >= 0)
                out[total + length++] = rejection;
        } else if (offsets[row] == offsets[row + 1]) {
            if (eos >= 0)
                out[total + length++] = eos;
        } else {
            length = encode_row(model, scratch, text + offsets[row], text + offsets[row + 1], cap, eos, out + total);
        }
        lengths[row] = length;
        if (length > 0)
            total += length;
    }
    free(scratch);
    return total;
}

typedef struct {
    int32_t row, slot;
} RefusedRow;

/* One independent range in an Arrow string chunk. Each worker writes its final contiguous ids and list offsets. */
typedef struct {
    const int32_t *offsets;
    const uint8_t *text, *valid;
    size_t start, count;
    int32_t *out, *ends;
    RefusedRow *refused;
    size_t kept, n_refused;
} ArrowRange;

typedef struct {
    const Model *model;
    ArrowRange *ranges;
    size_t count;
    _Atomic size_t next;
    int64_t cap;
    int32_t eos;
    int nfc;
} ArrowWork;

typedef struct {
    ArrowWork *work;
    Scratch *scratch;
} Worker;

static void *encode_ranges(void *arg) {
    ArrowWork *work = ((Worker *)arg)->work;
    Scratch *scratch = ((Worker *)arg)->scratch;
    for (;;) {
        size_t index = atomic_fetch_add_explicit(&work->next, 1, memory_order_relaxed);
        if (index >= work->count)
            return NULL;
        ArrowRange *range = &work->ranges[index];
        int32_t total = 0;
        range->ends[0] = 0;
        for (size_t i = 0; i < range->count; ++i) {
            size_t row = range->start + i;
            int32_t start = range->offsets[row], end = range->offsets[row + 1];
            if (start == end || !is_valid(range->valid, row))
                continue;
            const uint8_t *text = range->text;
            int32_t length = work->nfc && needs_nfc(work->model, text + start, text + end) ? -1
                : encode_row(work->model, scratch, text + start, text + end, work->cap, work->eos, range->out + total);
            if (length < 0) {
                range->refused[range->n_refused++] = (RefusedRow){(int32_t)i, (int32_t)range->kept};
            } else if (length > 0) {
                total += length;
                range->ends[++range->kept] = total;
            }
        }
    }
}

/* Returns 0, or -1 with no range encoded when the workers' scratch cannot be allocated. */
int native_bpe_encode_arrow(const Model *model, ArrowRange *ranges, size_t count, size_t workers,
                            int64_t cap, int32_t eos, int nfc) {
    enum { MAX_THREADS = 64 };
    pthread_t threads[MAX_THREADS];
    Worker workers_of[MAX_THREADS];
    ArrowWork work = {.model = model, .ranges = ranges, .count = count, .cap = cap, .eos = eos, .nfc = nfc};
    atomic_init(&work.next, 0);
    if (workers > MAX_THREADS)
        workers = MAX_THREADS;
    if (workers > count)
        workers = count;
    if (workers < 1)
        workers = 1;
    Scratch *scratch = calloc(workers, sizeof(Scratch));
    if (!scratch)
        return -1;
    size_t started = 0;
    for (size_t i = 0; i < workers; ++i)
        workers_of[i] = (Worker){&work, &scratch[i]};
    while (started + 1 < workers) {
        if (pthread_create(&threads[started], NULL, encode_ranges, &workers_of[started + 1]))
            break;
        ++started;
    }
    encode_ranges(&workers_of[0]);
    for (size_t i = 0; i < started; ++i)
        pthread_join(threads[i], NULL);
    free(scratch);
    return 0;
}

/* A tokenizer.json read for its model's vocab and merges without building Python objects. Anything it does not read
   the same way json.loads does (a duplicate key, a lone surrogate, a mixed merge format, a missing id) fails, and the
   caller parses the text in Python instead. */
typedef struct {
    uint8_t *data;
    size_t size, capacity;
} Bytes;

typedef struct {
    uint8_t *tokens;  /* the vocab spellings in UTF-8, back to back, in text order */
    int64_t *offsets; /* count + 1 */
    int32_t *ids;
    int64_t count;
    int32_t *merges; /* left, right and joined ids of each merge, in rank order */
    int64_t merge_count;
    int64_t vocab_span[2], merges_span[2]; /* byte spans of the two values in the text, -1 when absent */
    uint32_t *slots;                       /* token index + 1 by hash, 0 when free */
    size_t slot_mask;
} Parsed;

typedef struct {
    const uint8_t *at, *end;
    int failed, depth;
} Json;

enum { MAX_DEPTH = 256 };

static int reserve(Bytes *bytes, size_t more) {
    if (bytes->size + more <= bytes->capacity)
        return 1;
    size_t capacity = bytes->capacity ? bytes->capacity : 4096;
    while (capacity < bytes->size + more)
        capacity *= 2;
    uint8_t *data = realloc(bytes->data, capacity);
    if (!data)
        return 0;
    bytes->data = data;
    bytes->capacity = capacity;
    return 1;
}

static int append(Bytes *bytes, const void *source, size_t length) {
    if (!reserve(bytes, length))
        return 0;
    memcpy(bytes->data + bytes->size, source, length);
    bytes->size += length;
    return 1;
}

static void skip_space(Json *json) {
    while (json->at < json->end && (*json->at == ' ' || *json->at == '\n' || *json->at == '\r' || *json->at == '\t'))
        ++json->at;
}

static int take(Json *json, uint8_t c) {
    skip_space(json);
    if (json->at < json->end && *json->at == c) {
        ++json->at;
        return 1;
    }
    return 0;
}

static int hex4(const uint8_t *at, uint32_t *value) {
    *value = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned c = at[i], digit = c >= '0' && c <= '9' ? c - '0' : (c | 0x20) >= 'a' && (c | 0x20) <= 'f' ? (c | 0x20) - 'a' + 10 : 16;
        if (digit > 15)
            return 0;
        *value = *value << 4 | digit;
    }
    return 1;
}

static size_t utf8(uint32_t cp, uint8_t *out) {
    if (cp < 0x80) {
        out[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (uint8_t)(0xc0 | cp >> 6);
        out[1] = (uint8_t)(0x80 | (cp & 0x3f));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (uint8_t)(0xe0 | cp >> 12);
        out[1] = (uint8_t)(0x80 | (cp >> 6 & 0x3f));
        out[2] = (uint8_t)(0x80 | (cp & 0x3f));
        return 3;
    }
    out[0] = (uint8_t)(0xf0 | cp >> 18);
    out[1] = (uint8_t)(0x80 | (cp >> 12 & 0x3f));
    out[2] = (uint8_t)(0x80 | (cp >> 6 & 0x3f));
    out[3] = (uint8_t)(0x80 | (cp & 0x3f));
    return 4;
}

/* A JSON string at the cursor, decoded and appended to out when out is not NULL. */
static int read_string(Json *json, Bytes *out) {
    if (!take(json, '"'))
        return 0;
    for (;;) {
        const uint8_t *run = json->at;
        while (json->at < json->end && *json->at != '"' && *json->at != '\\' && *json->at >= 0x20)
            ++json->at;
        if (out && !append(out, run, (size_t)(json->at - run)))
            return 0;
        if (json->at >= json->end || *json->at < 0x20)
            return 0;
        if (*json->at++ == '"')
            return 1;
        if (json->at >= json->end)
            return 0;
        uint8_t escape = *json->at++, simple = 0;
        switch (escape) {
        case '"': case '\\': case '/': simple = escape; break;
        case 'b': simple = '\b'; break;
        case 'f': simple = '\f'; break;
        case 'n': simple = '\n'; break;
        case 'r': simple = '\r'; break;
        case 't': simple = '\t'; break;
        case 'u': break;
        default: return 0;
        }
        if (simple) {
            if (out && !append(out, &simple, 1))
                return 0;
            continue;
        }
        uint32_t cp, low;
        if (json->end - json->at < 4 || !hex4(json->at, &cp))
            return 0;
        json->at += 4;
        if (cp >= 0xdc00 && cp < 0xe000)
            return 0; /* a lone low surrogate */
        if (cp >= 0xd800 && cp < 0xdc00) {
            if (json->end - json->at < 6 || json->at[0] != '\\' || json->at[1] != 'u' || !hex4(json->at + 2, &low)
                || low < 0xdc00 || low >= 0xe000)
                return 0; /* a lone high surrogate */
            json->at += 6;
            cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
        }
        uint8_t encoded[4];
        if (out && !append(out, encoded, utf8(cp, encoded)))
            return 0;
    }
}

static int skip_value(Json *json);

static int skip_container(Json *json, uint8_t close, int keyed) {
    if (++json->depth > MAX_DEPTH)
        return 0;
    if (take(json, close)) {
        --json->depth;
        return 1;
    }
    do {
        if (keyed && (!read_string(json, NULL) || !take(json, ':')))
            return 0;
        if (!skip_value(json))
            return 0;
    } while (take(json, ','));
    --json->depth;
    return take(json, close);
}

static int skip_value(Json *json) {
    skip_space(json);
    if (json->at >= json->end)
        return 0;
    uint8_t c = *json->at;
    if (c == '"')
        return read_string(json, NULL);
    if (c == '{') {
        ++json->at;
        return skip_container(json, '}', 1);
    }
    if (c == '[') {
        ++json->at;
        return skip_container(json, ']', 0);
    }
    const uint8_t *start = json->at;
    while (json->at < json->end && (strchr("+-.0123456789eE", *json->at) || (*json->at >= 'a' && *json->at <= 'z')))
        ++json->at;
    return json->at > start;
}

static int read_id(Json *json, int32_t *id) {
    skip_space(json);
    int64_t value = 0;
    const uint8_t *start = json->at;
    while (json->at < json->end && *json->at >= '0' && *json->at <= '9' && value <= INT32_MAX)
        value = value * 10 + (*json->at++ - '0');
    if (json->at == start || value > INT32_MAX || (json->at - start > 1 && *start == '0'))
        return 0;
    if (json->at < json->end && strchr(".eE", *json->at))
        return 0; /* a float id stays with the Python parse */
    *id = (int32_t)value;
    return 1;
}

static uint32_t *find_slot(const Parsed *parsed, const uint8_t *token, size_t length) {
    for (size_t slot = mix(hash_bytes(token, length)) & parsed->slot_mask;; slot = (slot + 1) & parsed->slot_mask) {
        uint32_t index = parsed->slots[slot];
        if (!index)
            return &parsed->slots[slot];
        const uint8_t *spelled = parsed->tokens + parsed->offsets[index - 1];
        if ((size_t)(parsed->offsets[index] - parsed->offsets[index - 1]) == length && !memcmp(spelled, token, length))
            return &parsed->slots[slot];
    }
}

int32_t native_bpe_parsed_id(const Parsed *parsed, const uint8_t *token, size_t length) {
    uint32_t index = *find_slot(parsed, token, length);
    return index ? parsed->ids[index - 1] : -1;
}

static int read_vocab(Json *json, Parsed *parsed) {
    Bytes tokens = {0}, offsets = {0}, ids = {0};
    int64_t zero = 0;
    int ok = take(json, '{') && append(&offsets, &zero, sizeof(zero));
    if (ok && !take(json, '}')) {
        do {
            int32_t id;
            ok = read_string(json, &tokens) && take(json, ':') && read_id(json, &id) && append(&ids, &id, sizeof(id));
            int64_t end = (int64_t)tokens.size;
            ok = ok && append(&offsets, &end, sizeof(end));
        } while (ok && take(json, ','));
        ok = ok && take(json, '}');
    }
    parsed->tokens = tokens.data, parsed->offsets = (int64_t *)offsets.data, parsed->ids = (int32_t *)ids.data;
    parsed->count = (int64_t)(ids.size / sizeof(int32_t));
    if (!ok || parsed->count >= INT32_MAX)
        return 0;
    size_t size = 16;
    while (size < 2 * (size_t)parsed->count)
        size *= 2;
    parsed->slot_mask = size - 1;
    if (!(parsed->slots = calloc(size, sizeof(uint32_t))))
        return 0;
    int32_t top = 0;
    for (int64_t i = 0; i < parsed->count; ++i) {
        uint32_t *slot = find_slot(parsed, parsed->tokens + parsed->offsets[i], (size_t)(parsed->offsets[i + 1] - parsed->offsets[i]));
        if (*slot)
            return 0; /* a key listed twice */
        *slot = (uint32_t)i + 1;
        top = parsed->ids[i] > top ? parsed->ids[i] : top;
    }
    if (parsed->count && (int64_t)top >= 64 * parsed->count)
        return 0; /* ids this sparse stay with the Python parse */
    uint8_t *seen = calloc((size_t)top / 8 + 1, 1);
    if (!seen)
        return 0;
    int unique = 1;
    for (int64_t i = 0; i < parsed->count && unique; ++i) {
        uint32_t id = (uint32_t)parsed->ids[i];
        unique = !(seen[id / 8] >> (id % 8) & 1);
        seen[id / 8] |= (uint8_t)(1u << (id % 8));
    }
    free(seen);
    return unique; /* an id two spellings share stays with the Python parse */
}

/* The merges as left and right spellings: "left right" strings split at the first space, or two string lists. */
static int read_merges(Json *json, Bytes *sides, Bytes *ends) {
    if (!take(json, '['))
        return 0;
    if (take(json, ']'))
        return 1;
    int listed = -1;
    do {
        skip_space(json);
        int list = json->at < json->end && *json->at == '[';
        if (listed >= 0 && list != listed)
            return 0;
        listed = list;
        size_t start = sides->size;
        int64_t middle, end;
        if (list) {
            if (!take(json, '[') || !read_string(json, sides))
                return 0;
            middle = (int64_t)sides->size;
            if (!take(json, ',') || !read_string(json, sides) || !take(json, ']'))
                return 0;
        } else {
            if (!read_string(json, sides) || sides->size == start)
                return 0;
            const uint8_t *space = memchr(sides->data + start, ' ', sides->size - start);
            if (!space)
                return 0;
            middle = space - sides->data;
            memmove((uint8_t *)space, space + 1, sides->size - (size_t)middle - 1);
            --sides->size;
        }
        end = (int64_t)sides->size;
        if (!append(ends, &middle, sizeof(middle)) || !append(ends, &end, sizeof(end)))
            return 0;
    } while (take(json, ','));
    return take(json, ']');
}

static int resolve_merges(Parsed *parsed, const Bytes *sides, const Bytes *ends) {
    int64_t count = (int64_t)(ends->size / (2 * sizeof(int64_t))), start = 0;
    const int64_t *bounds = (const int64_t *)ends->data;
    parsed->merge_count = count;
    if (!(parsed->merges = malloc((size_t)(count ? count : 1) * 3 * sizeof(int32_t))))
        return 0;
    for (int64_t i = 0; i < count; ++i) {
        int64_t middle = bounds[2 * i], end = bounds[2 * i + 1];
        const uint8_t *left = sides->data + start;
        int32_t *merge = &parsed->merges[3 * i];
        merge[0] = native_bpe_parsed_id(parsed, left, (size_t)(middle - start));
        merge[1] = native_bpe_parsed_id(parsed, sides->data + middle, (size_t)(end - middle));
        merge[2] = native_bpe_parsed_id(parsed, left, (size_t)(end - start)); /* the spellings are back to back */
        start = end;
        if (merge[0] < 0 || merge[1] < 0 || merge[2] < 0)
            return 0;
    }
    return 1;
}

static int read_model(Json *json, Parsed *parsed, const uint8_t *text, Bytes *sides, Bytes *ends) {
    if (!take(json, '{'))
        return 0;
    if (take(json, '}'))
        return 1;
    do {
        Bytes key = {0};
        int ok = read_string(json, &key) && take(json, ':');
        int vocab = ok && key.size == 5 && !memcmp(key.data, "vocab", 5);
        int merges = ok && key.size == 6 && !memcmp(key.data, "merges", 6);
        free(key.data);
        if (!ok)
            return 0;
        skip_space(json);
        int64_t *span = vocab ? parsed->vocab_span : merges ? parsed->merges_span : NULL;
        if (span && span[0] >= 0)
            return 0; /* a key listed twice */
        if (span)
            span[0] = json->at - text;
        if (!(vocab ? read_vocab(json, parsed) : merges ? read_merges(json, sides, ends) : skip_value(json)))
            return 0;
        if (span)
            span[1] = json->at - text;
    } while (take(json, ','));
    return take(json, '}');
}

void native_bpe_parsed_free(Parsed *parsed) {
    if (!parsed)
        return;
    free(parsed->tokens);
    free(parsed->offsets);
    free(parsed->ids);
    free(parsed->merges);
    free(parsed->slots);
    free(parsed);
}

/* NULL when the text is not read here; the caller then parses it in Python. */
Parsed *native_bpe_parse(const uint8_t *text, size_t size) {
    Parsed *parsed = calloc(1, sizeof(Parsed));
    if (!parsed)
        return NULL;
    parsed->vocab_span[0] = parsed->merges_span[0] = -1;
    Json json = {.at = text, .end = text + size};
    Bytes sides = {0}, ends = {0};
    int models = 0, ok = take(&json, '{');
    if (ok && !take(&json, '}')) {
        do {
            Bytes key = {0};
            ok = read_string(&json, &key) && take(&json, ':');
            int model = ok && key.size == 5 && !memcmp(key.data, "model", 5);
            free(key.data);
            ok = ok && (model ? ++models == 1 && read_model(&json, parsed, text, &sides, &ends) : skip_value(&json));
        } while (ok && take(&json, ','));
        ok = ok && take(&json, '}');
    }
    skip_space(&json);
    ok = ok && json.at == json.end && parsed->vocab_span[0] >= 0 && parsed->merges_span[0] >= 0;
    ok = ok && resolve_merges(parsed, &sides, &ends);
    free(sides.data);
    free(ends.data);
    if (!ok) {
        native_bpe_parsed_free(parsed);
        return NULL;
    }
    return parsed;
}
