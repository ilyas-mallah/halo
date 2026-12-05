#include "native_bpe.h"

static int32_t whole_word(const Model *model, const uint8_t *text, size_t length, uint32_t hash) {
    for (size_t slot = hash & model->word_mask;; slot = (slot + 1) & model->word_mask) {
        const Word *word = &model->words[slot];
        if (!word->length)
            return -1;
        if (word->hash == hash && word->length == length && !memcmp(model->spellings + word->offset, text, length))
            return word->id;
    }
}

static void link(const Model *model, Symbol *symbol, const Symbol *symbols) {
    symbol->rank = INT32_MAX;
    if (symbol->next < 0)
        return;
    uint64_t key = pair_key(symbol->id, symbols[symbol->next].id);
    for (size_t slot = mix(key) & model->merge_mask;; slot = (slot + 1) & model->merge_mask) {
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
        symbols[i] = (Symbol){.id = model->byte_ids[text[i]], .prev = (int32_t)i - 1, .next = i + 1 < n ? (int32_t)i + 1 : -1};
    for (size_t i = 0; i < n; ++i)
        link(model, &symbols[i], symbols);
    return merge_symbols(model, symbols, out);
}

/* One symbol per vocabulary character, one per UTF-8 byte of a character absent from the vocabulary (byte fallback).
   Every space is one U+2581 marker; the merge step then joins markers ("▁▁") and the following word as the model says. */
static int sentencepiece_piece(const Model *model, Symbol *symbols, const uint8_t *text, size_t n, int32_t *out) {
    if (n > MAX_PIECE)
        return -1;
    static const uint8_t marker[3] = {0xe2, 0x96, 0x81};
    int32_t marker_id = model->words ? whole_word(model, marker, 3, hash_bytes(marker, 3)) : -1;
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
        int32_t id = model->words ? whole_word(model, text + i, width, hash_bytes(text + i, width)) : -1;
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
enum { CACHE_SETS = 1 << 15, CACHE_BYTES = 16, CACHE_IDS = 3 };
typedef struct {
    uint64_t text[2];
    uint8_t length, count; /* length 0 marks an empty slot */
    int32_t ids[CACHE_IDS];
} CacheSlot;
typedef struct {
    Symbol symbols[MAX_PIECE];
    CacheSlot cache[2 * CACHE_SETS];
} Scratch;

static int encode_piece(const Model *model, Scratch *scratch, const uint8_t *text, size_t n, int32_t *out) {
    if (n == 1 && model->style != SENTENCEPIECE) {
        out[0] = model->byte_ids[text[0]];
        return 1;
    }
    CacheSlot *set = NULL;
    uint64_t key[2] = {0, 0};
    if (n <= CACHE_BYTES) {
        memcpy(key, text, n);
        set = &scratch->cache[2 * (mix(key[0] ^ (key[1] + n) * UINT64_C(0x9e3779b97f4a7c15)) & (CACHE_SETS - 1))];
        for (int way = 0; way < 2; ++way) {
            CacheSlot *slot = &set[way];
            if (slot->length == n && slot->text[0] == key[0] && slot->text[1] == key[1]) {
                int count = slot->count;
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
    int count = 1;
    if (model->style == SENTENCEPIECE)
        count = sentencepiece_piece(model, scratch->symbols, text, n, out);
    else if (!model->words || (out[0] = whole_word(model, text, n, hash_bytes(text, n))) < 0)
        count = merge_piece(model, scratch->symbols, text, n, out);
    if (set && count > 0 && count <= CACHE_IDS) {
        set[1] = set[0];
        set[0] = (CacheSlot){.text = {key[0], key[1]}, .length = (uint8_t)n, .count = (uint8_t)count};
        memcpy(set[0].ids, out, (size_t)count * sizeof(int32_t));
    }
    return count;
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

static Letters letters(const Model *model, const uint8_t *at, const uint8_t *end) {
    const uint8_t *last_both = at, *next;
    unsigned cls = class_at(model, at, end, &next);
    while (cls & UPPERS) {
        at = next;
        if (cls & LOWERS)
            last_both = at;
        cls = class_at(model, at, end, &next);
    }
    Letters found = {last_both, at};
    if (cls & LOWERS) {
        while (cls & LOWERS) {
            at = next;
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
static const uint8_t *next_added(const Model *model, const uint8_t *at, const uint8_t *end, const uint8_t **stop,
                                 int32_t *id) {
    for (; at < end; ++at) {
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
    while (at < end && length < cap) {
        const uint8_t *stop = end;
        int32_t id = -1;
        const uint8_t *until = next_added(model, at, end, &stop, &id);
        while (at < until && length < cap) {
            const uint8_t *next = piece_end(model, at, until);
            int n = encode_piece(model, scratch, at, (size_t)(next - at), out + length);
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
