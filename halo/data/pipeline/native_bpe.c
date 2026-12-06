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
    if (!model->words ||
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
    if (n == 1) {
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

/* piece_end when start and every byte that decides the piece are ASCII, NULL when one is not (then piece_end reads the
   piece again with the class table). The same steps as piece_end, on the ASCII classes. */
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
        return apostrophe(at, end);
    }
    /* A capital and lowercase letters, with or without the space before it. */
    const uint8_t *capital = *start == ' ' ? after : start;
    if (capital + 1 < end && *capital >= 'A' && *capital <= 'Z' && capital[1] >= 'a' && capital[1] <= 'z') {
        const uint8_t *at = skip_range(capital + 1, end, 'a', 'z');
        if (at < end && *at >= 0x80)
            return NULL;
        return apostrophe(at, end);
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
            return apostrophe(at, end);
    }
    if (first & NUMBER) {
        const uint8_t *at = after;
        for (int i = 1; i < 3 && at < end; ++i) {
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
    const uint8_t *after;
    unsigned first = class_at(model, start, end, &after);
    int lead = !(first & (LETTER | NUMBER | NEWLINE));
    if (lead || (first & LETTER)) {
        Letters led = lead ? letters(model, after, end) : (Letters){after, after};
        const uint8_t *at = led.lower;
        if (at == after) {
            Letters bare = first & (UPPERS | LOWERS) ? letters(model, start, end) : (Letters){start, start};
            at = bare.lower > start ? bare.lower : (led.upper > after ? led.upper : bare.upper);
        }
        if (at > start)
            return apostrophe(at, end);
    }
    if (first & NUMBER) {
        const uint8_t *at = after, *next;
        for (int i = 1; i < 3 && (class_at(model, at, end, &next) & NUMBER); ++i)
            at = next;
        return at;
    }
    const uint8_t *symbols = *start == ' ' ? after : start, *at = symbols, *next;
    while (at < end && !(class_at(model, at, end, &next) & (SPACE | LETTER | NUMBER)))
        at = next;
    if (at > symbols) {
        while (at < end && (*at == '\r' || *at == '\n' || *at == '/'))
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

static int is_valid(const uint8_t *valid, size_t row) {
    return !valid || (valid[row / 8] >> (row % 8) & 1);
}

/* The output has room for one id per byte and EOS. A negative length sends the row to stock. */
static int32_t encode_row(const Model *model, Scratch *scratch, const uint8_t *at, const uint8_t *end,
                          int64_t cap, int32_t eos, int32_t *out) {
    int64_t length = 0;
    const int ascii = model->ascii_runs; /* once a row, not once a piece */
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
