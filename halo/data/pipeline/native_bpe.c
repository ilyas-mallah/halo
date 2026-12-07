#include "native_bpe.h"
#ifdef __SSE2__
#include <emmintrin.h>
#endif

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

/* One symbol per vocabulary character, one per UTF-8 byte of a character absent from the vocabulary (byte fallback).
   Every space is one U+2581 marker; the merge step then joins markers ("▁▁") and the following word as the model says.
   The links between the symbols of a byte fallback run are in a table of every pair of bytes; every other link probes the
   merge table. */
static int sentencepiece_piece(const Model *model, Symbol *symbols, const uint8_t *text, size_t n, int32_t *out) {
    if (n > MAX_PIECE)
        return -1;
    static const uint8_t marker[3] = {0xe2, 0x96, 0x81};
    int32_t marker_id = model->words ? whole_word_of(model, marker, 3) : -1;
    int32_t source[MAX_PIECE]; /* the byte a byte fallback symbol came from, -1 any other symbol */
    size_t count = 0, i = 0;
    while (i < n) {
        if (text[i] == ' ') {
            source[count] = -1;
            symbols[count++].id = marker_id;
            ++i;
            continue;
        }
        unsigned c = text[i];
        size_t width = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
        if (!width || i + width > n) {
            source[count] = (int32_t)text[i];
            symbols[count++].id = model->byte_ids[text[i++]];
            continue;
        }
        int32_t id = model->words ? whole_word_of(model, text + i, width) : -1;
        if (id >= 0) {
            source[count] = -1;
            symbols[count++].id = id;
        } else {
            for (size_t j = 0; j < width; ++j) {
                source[count] = (int32_t)text[i + j];
                symbols[count++].id = model->byte_ids[text[i + j]];
            }
        }
        i += width;
    }
    for (size_t j = 0; j < count; ++j) {
        symbols[j].prev = (int32_t)j - 1;
        symbols[j].next = j + 1 < count ? (int32_t)j + 1 : -1;
    }
    for (size_t j = 0; j < count; ++j) {
        if (j + 1 < count && source[j] >= 0 && source[j + 1] == source[j] + 1) { /* inside a byte fallback run */
            const struct Pair *pair = &model->byte_pairs[source[j] << 8 | source[j + 1]];
            symbols[j].rank = pair->rank;
            symbols[j].joined = pair->joined;
        } else {
            link(model, &symbols[j], symbols);
        }
    }
    return count ? merge_symbols(model, symbols, out) : 0;
}

/* A worker's own state: the merge symbols and a two way cache of short pieces and their ids. A slot holds the piece's
   words and its length, compared whole, so a hit returns what the merge returned; a collision evicts. */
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

/* The ids of a piece the cache does not hold, from the vocabulary characters and the merges, then into the cache when
   they are three or fewer. Out of line: a piece the cache holds, which is most of them, does not reach it. */
__attribute__((noinline)) static int encode_miss(const Model *model, Scratch *scratch, const uint8_t *text, size_t n,
                                                 const uint64_t key[2], CacheSlot *set, int32_t *out) {
    int count = sentencepiece_piece(model, scratch->symbols, text, n, out);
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
    uint64_t key[2] = {0, 0};
    CacheSlot *set = NULL;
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

/* The end of the piece at start. A literal U+2581 extends a space run. Keep the > </ merge together. */
static const uint8_t *piece_end(const uint8_t *start, const uint8_t *end) {
    const uint8_t *at = start + 1;
    while (at < end && !(*at == ' ' && at[-1] != ' ' &&
           !(at[-1] == 0x81 && at - start >= 3 && at[-2] == 0x96 && at[-3] == 0xe2) &&
           !(at[-1] == '>' && end - at > 2 && at[1] == '<' && at[2] == '/')))
        ++at;
    return at;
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
        if (!model->added_first[*at])
            continue;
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

static int is_valid(const uint8_t *valid, size_t row) {
    return !valid || (valid[row / 8] >> (row % 8) & 1);
}

/* The output has room for one id per byte and EOS. A negative length sends the row to stock. */
static int32_t encode_row(const Model *model, Scratch *scratch, const uint8_t *at, const uint8_t *end,
                          int64_t cap, int32_t eos, int32_t *out) {
    int64_t length = 0;
    while (at < end && length < cap) {
        const uint8_t *stop = end;
        int32_t id = -1;
        const uint8_t *until = next_added(model, at, end, &stop, &id);
        while (at < until && length < cap) {
            const uint8_t *next = piece_end(at, until);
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

typedef struct {
    const uint8_t *offsets, *text, *valid;
    size_t offsets_size, text_size, valid_size, start, count;
} ArrowChunk;

typedef struct {
    size_t chunk, row, count, ids_at, ends_at, refused_at;
    size_t kept, n_refused, ids_count;
} ArrowRange;

typedef struct {
    int32_t *ids, *ends;
    RefusedRow *refused;
    ArrowRange *ranges;
    size_t ids_capacity, rows, ranges_capacity;
} ArrowOutput;

enum { ARROW_SCRATCH = -1, ARROW_INVALID = -2, ARROW_WORKSPACE = -3 };

typedef struct {
    const Model *model;
    const ArrowChunk *chunks;
    ArrowOutput *output;
    size_t count;
    _Atomic size_t next;
    _Atomic int invalid;
    int64_t cap;
    int32_t eos;
} ArrowWork;

typedef struct {
    ArrowWork *work;
    Scratch *scratch;
} Worker;

static int32_t arrow_offset(const ArrowChunk *chunk, size_t row) {
    int32_t value;
    memcpy(&value, chunk->offsets + row * sizeof(value), sizeof(value));
    return value;
}

static int valid_utf8(const uint8_t *at, const uint8_t *end) {
    while (at < end) {
        if ((size_t)(end - at) >= sizeof(uint64_t)) {
            uint64_t word;
            memcpy(&word, at, sizeof(word));
            if (!(word & UINT64_C(0x8080808080808080))) {
                at += sizeof(word);
                continue;
            }
        }
        unsigned first = *at++;
        if (first < 0x80)
            continue;
        if (first < 0xc2 || first > 0xf4)
            return 0;
        size_t tail = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if ((size_t)(end - at) < tail)
            return 0;
        unsigned low = first == 0xe0 ? 0xa0 : first == 0xf0 ? 0x90 : 0x80;
        unsigned high = first == 0xed ? 0x9f : first == 0xf4 ? 0x8f : 0xbf;
        if (*at < low || *at > high)
            return 0;
        ++at;
        for (size_t i = 1; i < tail; ++i)
            if ((*at++ & 0xc0) != 0x80)
                return 0;
    }
    return 1;
}

static int encode_range(const ArrowWork *work, Scratch *scratch, ArrowRange *range) {
    const ArrowChunk *chunk = &work->chunks[range->chunk];
    size_t first = chunk->start + range->row;
    int32_t start = arrow_offset(chunk, first), limit = arrow_offset(chunk, first + range->count);
    int32_t *ids = work->output->ids + range->ids_at, *ends = work->output->ends + range->ends_at;
    RefusedRow *refused = work->output->refused + range->refused_at;
    int32_t total = 0;
    ends[0] = 0;
    for (size_t i = 0; i < range->count; ++i) {
        size_t row = first + i;
        int32_t end = arrow_offset(chunk, row + 1);
        if (end < start || end > limit)
            return 0;
        if (start < end && is_valid(chunk->valid, row)) {
            const uint8_t *text = chunk->text;
            if (!valid_utf8(text + start, text + end))
                return 0;
            int32_t length = encode_row(work->model, scratch, text + start, text + end, work->cap, work->eos, ids + total);
            if (length < 0) {
                refused[range->n_refused++] = (RefusedRow){(int32_t)i, (int32_t)range->kept};
            } else if (length > 0) {
                total += length;
                ends[++range->kept] = total;
            }
        }
        start = end;
    }
    range->ids_count = (size_t)total;
    return 1;
}

static void *encode_ranges(void *arg) {
    ArrowWork *work = ((Worker *)arg)->work;
    Scratch *scratch = ((Worker *)arg)->scratch;
    while (!atomic_load_explicit(&work->invalid, memory_order_relaxed)) {
        size_t index = atomic_fetch_add_explicit(&work->next, 1, memory_order_relaxed);
        if (index >= work->count)
            break;
        if (!encode_range(work, scratch, &work->output->ranges[index]))
            atomic_store_explicit(&work->invalid, 1, memory_order_relaxed);
    }
    return NULL;
}

/* Prefix capacities reserve nonoverlapping output spans. Workers write compact ids within each span. */
static int64_t schedule_ranges(const ArrowChunk *chunks, size_t count, ArrowOutput *output,
                               size_t grain, size_t workspace) {
    size_t jobs = 0, ids = 0, rows = 0;
    for (size_t i = 0; i < count; ++i) {
        const ArrowChunk *chunk = &chunks[i];
        if (!chunk->count)
            continue;
        size_t limit = chunk->start + chunk->count;
        if (limit < chunk->start || !chunk->offsets || limit >= chunk->offsets_size / sizeof(int32_t) ||
            (chunk->valid && (limit - 1) / 8 >= chunk->valid_size) || chunk->count > output->rows - rows)
            return ARROW_INVALID;
        int32_t start = arrow_offset(chunk, chunk->start);
        for (size_t row = 0; row < chunk->count;) {
            size_t n = chunk->count - row;
            if (n > grain)
                n = grain;
            int32_t end = arrow_offset(chunk, chunk->start + row + n);
            if (start < 0 || end < start || (size_t)end > chunk->text_size || (end > start && !chunk->text))
                return ARROW_INVALID;
            size_t capacity = (size_t)(end - start) + n;
            if (capacity > workspace)
                return ARROW_WORKSPACE;
            if (jobs >= output->ranges_capacity || capacity > output->ids_capacity - ids)
                return ARROW_INVALID;
            output->ranges[jobs] = (ArrowRange){i, row, n, ids, rows + jobs, rows, 0, 0, 0};
            ++jobs;
            ids += capacity;
            rows += n;
            row += n;
            start = end;
        }
    }
    return (int64_t)jobs;
}

/* Returns the output range count or a negative status. No outputs may be used on error. */
int64_t native_bpe_encode_column(const Model *model, const ArrowChunk *chunks, size_t count, ArrowOutput *output,
                                 size_t grain, size_t workspace, size_t workers, int64_t cap, int32_t eos) {
    if (!grain || workspace > INT32_MAX)
        return ARROW_INVALID;
    int64_t jobs = schedule_ranges(chunks, count, output, grain, workspace);
    if (jobs <= 0)
        return jobs;
    enum { MAX_THREADS = 64 };
    pthread_t threads[MAX_THREADS];
    Worker workers_of[MAX_THREADS];
    ArrowWork work = {.model = model, .chunks = chunks, .output = output, .count = (size_t)jobs, .cap = cap, .eos = eos};
    atomic_init(&work.next, 0);
    atomic_init(&work.invalid, 0);
    if (workers > MAX_THREADS)
        workers = MAX_THREADS;
    if (workers > (size_t)jobs)
        workers = (size_t)jobs;
    if (workers < 1)
        workers = 1;
    Scratch *scratch = calloc(workers, sizeof(Scratch));
    if (!scratch)
        return ARROW_SCRATCH;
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
    return atomic_load_explicit(&work.invalid, memory_order_relaxed) ? ARROW_INVALID : jobs;
}
