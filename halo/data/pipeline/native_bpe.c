/* Byte level BPE encoder driven by tables taken from a tokenizer.json: added token matching, the split grammar,
   byte level merges and a per process piece cache, writing token ids straight into flat buffers. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Code point classes, one byte per code point, filled from the regex engine the stock tokenizer runs on. */
enum { LETTER = 1, NUMBER = 2, SPACE = 4, UPPERS = 8, LOWERS = 16, NEWLINE = 32, NFC_STOP = 64 };
/* Split grammars: words by case runs with an optional contraction suffix, or contractions first and letter runs. */
enum { CASED_WORDS = 0, LETTER_RUNS = 1 };

typedef struct {
    uint64_t key;
    int32_t rank;
    int32_t id;
} Merge;

typedef struct {
    uint32_t hash, length, offset;
    int32_t id;
} Word;

/* A cached piece: up to CACHE_BYTES bytes and CACHE_IDS ids, overwritten on collision. */
enum { CACHE_BYTES = 30, CACHE_IDS = 8, CACHE_SLOTS = 1 << 16 };
typedef struct {
    uint32_t hash;
    uint8_t length, count;
    uint8_t bytes[CACHE_BYTES];
    int32_t ids[CACHE_IDS];
} Cached;

typedef struct {
    int32_t byte_ids[256];
    const uint8_t *classes;
    Merge *merges;
    size_t merge_mask;
    Word *words; /* whole piece lookup, only when the model skips merges for known words */
    size_t word_mask;
    uint8_t *spellings;
    /* Added tokens, leftmost longest: bucket by the first two bytes, longest first, then single byte tokens. */
    uint8_t added_first[256];
    int32_t added_single[256];
    uint32_t *added_buckets; /* 65537 offsets into added_order */
    uint32_t *added_order;
    uint32_t *added_offsets; /* spelling of token i is added_text[added_offsets[i] .. added_offsets[i + 1]] */
    int32_t *added_ids;
    uint8_t *added_text;
    int style;
    int contractions;
    int max_digits;
    Cached *cache;
    /* Scratch for pieces of any length. */
    struct Symbol *symbols;
    uint64_t *heap;
    size_t scratch;
} Model;

typedef struct Symbol {
    int32_t id;
    int32_t prev, next; /* -1 at the ends */
    int32_t rank;       /* rank of the merge with the next symbol, INT32_MAX when none */
    int32_t joined;
} Symbol;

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

void native_bpe_free(Model *model) {
    if (!model)
        return;
    free(model->merges);
    free(model->words);
    free(model->spellings);
    free(model->added_buckets);
    free(model->added_order);
    free(model->added_offsets);
    free(model->added_ids);
    free(model->added_text);
    free(model->cache);
    free(model->symbols);
    free(model->heap);
    free(model);
}

static void *copy(const void *source, size_t size) {
    void *target = malloc(size ? size : 1);
    if (target && size)
        memcpy(target, source, size);
    return target;
}

/* merges: rank ordered triples (left, right, joined). words: byte spellings with offsets, NULL when merges always run.
   added: spellings with offsets, ids and the bucket order built by the caller. classes stays owned by the caller. */
Model *native_bpe_open(const int32_t *byte_ids, const uint8_t *classes, const int32_t *merges, size_t merge_count,
                       const uint8_t *spellings, const uint32_t *word_offsets, const int32_t *word_ids,
                       size_t word_count, const uint8_t *added_text, const uint32_t *added_offsets,
                       const int32_t *added_ids, size_t added_count, const uint32_t *added_buckets,
                       const uint32_t *added_order, const int32_t *added_single, int style, int contractions, int max_digits) {
    Model *model = calloc(1, sizeof(*model));
    if (!model)
        return NULL;
    memcpy(model->byte_ids, byte_ids, sizeof(model->byte_ids));
    model->classes = classes;
    model->style = style;
    model->contractions = contractions;
    model->max_digits = max_digits;
    size_t merge_size = table_size(merge_count);
    model->merge_mask = merge_size - 1;
    model->merges = malloc(merge_size * sizeof(Merge));
    model->cache = calloc(CACHE_SLOTS, sizeof(Cached));
    model->added_buckets = copy(added_buckets, 65537 * sizeof(uint32_t));
    model->added_order = copy(added_order, added_count * sizeof(uint32_t));
    model->added_offsets = copy(added_offsets, (added_count + 1) * sizeof(uint32_t));
    model->added_ids = copy(added_ids, added_count * sizeof(int32_t));
    model->added_text = copy(added_text, added_offsets[added_count]);
    if (!model->merges || !model->cache || !model->added_buckets || !model->added_order || !model->added_offsets ||
        !model->added_ids || !model->added_text)
        goto fail;
    memcpy(model->added_single, added_single, sizeof(model->added_single));
    for (size_t i = 0; i < added_count; ++i)
        model->added_first[added_text[added_offsets[i]]] = 1;
    for (size_t i = 0; i < merge_size; ++i)
        model->merges[i].rank = -1;
    for (size_t rank = 0; rank < merge_count; ++rank) {
        uint64_t key = pair_key(merges[3 * rank], merges[3 * rank + 1]);
        size_t slot = mix(key) & model->merge_mask;
        while (model->merges[slot].rank >= 0 && model->merges[slot].key != key)
            slot = (slot + 1) & model->merge_mask;
        if (model->merges[slot].rank < 0) /* a repeated pair keeps its first rank */
            model->merges[slot] = (Merge){key, (int32_t)rank, merges[3 * rank + 2]};
    }
    if (spellings) {
        size_t word_size = table_size(word_count);
        model->word_mask = word_size - 1;
        model->words = calloc(word_size, sizeof(Word));
        model->spellings = copy(spellings, word_offsets[word_count]);
        if (!model->words || !model->spellings)
            goto fail;
        for (size_t i = 0; i < word_count; ++i) {
            uint32_t start = word_offsets[i], length = word_offsets[i + 1] - start;
            uint32_t hash = hash_bytes(spellings + start, length);
            size_t slot = hash & model->word_mask;
            while (model->words[slot].length)
                slot = (slot + 1) & model->word_mask;
            model->words[slot] = (Word){hash, length, start, word_ids[i]};
        }
    }
    return model;
fail:
    native_bpe_free(model);
    return NULL;
}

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

/* Lowest rank first, leftmost among equal ranks: (rank << 32 | position) ordered in a binary min heap. */
static void heap_push(uint64_t *heap, size_t *size, uint64_t value) {
    size_t at = (*size)++;
    while (at && heap[(at - 1) / 2] > value) {
        heap[at] = heap[(at - 1) / 2];
        at = (at - 1) / 2;
    }
    heap[at] = value;
}

static uint64_t heap_pop(uint64_t *heap, size_t *size) {
    uint64_t top = heap[0], last = heap[--*size];
    size_t at = 0;
    for (;;) {
        size_t child = 2 * at + 1;
        if (child >= *size)
            break;
        if (child + 1 < *size && heap[child + 1] < heap[child])
            ++child;
        if (heap[child] >= last)
            break;
        heap[at] = heap[child];
        at = child;
    }
    heap[at] = last;
    return top;
}

static void merge_at(const Model *model, Symbol *symbols, int32_t at) {
    Symbol *left = &symbols[at];
    int32_t gone = left->next;
    left->id = left->joined;
    left->next = symbols[gone].next;
    if (left->next >= 0)
        symbols[left->next].prev = at;
    symbols[gone].rank = INT32_MAX;
    symbols[gone].id = -1;
    link(model, left, symbols);
    if (left->prev >= 0)
        link(model, &symbols[left->prev], symbols);
}

static int reserve(Model *model, size_t n) {
    if (n > model->scratch) {
        size_t size = n < 4096 ? 4096 : 2 * n;
        Symbol *symbols = realloc(model->symbols, size * sizeof(Symbol));
        if (!symbols)
            return -1;
        model->symbols = symbols;
        uint64_t *heap = realloc(model->heap, 3 * size * sizeof(uint64_t));
        if (!heap)
            return -1;
        model->heap = heap;
        model->scratch = size;
    }
    return 0;
}

/* Merges the n symbols in scratch, linked in order. Short runs scan for the lowest rank, long ones use the heap. */
static int merge_symbols(Model *model, size_t n, int32_t *out) {
    Symbol *symbols = model->symbols;
    for (size_t i = 0; i < n; ++i) {
        symbols[i].prev = (int32_t)i - 1;
        symbols[i].next = i + 1 < n ? (int32_t)i + 1 : -1;
    }
    for (size_t i = 0; i < n; ++i)
        link(model, &symbols[i], symbols);
    if (n <= 64) {
        for (;;) {
            int32_t best = -1, rank = INT32_MAX;
            for (int32_t i = 0; i >= 0; i = symbols[i].next)
                if (symbols[i].rank < rank)
                    rank = symbols[best = i].rank;
            if (best < 0)
                break;
            merge_at(model, symbols, best);
        }
    } else {
        size_t size = 0;
        for (size_t i = 0; i < n; ++i)
            if (symbols[i].rank != INT32_MAX)
                heap_push(model->heap, &size, (uint64_t)symbols[i].rank << 32 | i);
        while (size) {
            uint64_t top = heap_pop(model->heap, &size);
            int32_t at = (int32_t)(uint32_t)top, rank = (int32_t)(top >> 32);
            if (symbols[at].id < 0 || symbols[at].rank != rank)
                continue; /* stale: the symbol merged away or its pair changed */
            int32_t prev = symbols[at].prev;
            merge_at(model, symbols, at);
            if (symbols[at].rank != INT32_MAX)
                heap_push(model->heap, &size, (uint64_t)symbols[at].rank << 32 | (uint32_t)at);
            if (prev >= 0 && symbols[prev].rank != INT32_MAX)
                heap_push(model->heap, &size, (uint64_t)symbols[prev].rank << 32 | (uint32_t)prev);
            if (size + 2 >= 3 * model->scratch) { /* rebuild from the live symbols so the heap stays bounded */
                size = 0;
                for (int32_t i = 0; i >= 0; i = symbols[i].next)
                    if (symbols[i].rank != INT32_MAX)
                        heap_push(model->heap, &size, (uint64_t)symbols[i].rank << 32 | (uint32_t)i);
            }
        }
    }
    int count = 0;
    for (int32_t i = 0; n && i >= 0; i = symbols[i].next)
        out[count++] = symbols[i].id;
    return count;
}

/* Byte level: one symbol per byte of a piece of n >= 2 bytes. */
static int merge_piece(Model *model, const uint8_t *text, size_t n, int32_t *out) {
    if (reserve(model, n))
        return -1;
    for (size_t i = 0; i < n; ++i)
        model->symbols[i].id = model->byte_ids[text[i]];
    return merge_symbols(model, n, out);
}

static int encode_piece(Model *model, const uint8_t *text, size_t n, int32_t *out) {
    if (n == 1) {
        out[0] = model->byte_ids[text[0]];
        return 1;
    }
    uint32_t hash = hash_bytes(text, n);
    Cached *cached = &model->cache[(hash ^ hash >> 16) & (CACHE_SLOTS - 1)];
    if (n <= CACHE_BYTES && cached->length == n && cached->hash == hash && !memcmp(cached->bytes, text, n)) {
        memcpy(out, cached->ids, cached->count * sizeof(int32_t));
        return cached->count;
    }
    int count;
    int32_t id = model->words ? whole_word(model, text, n, hash) : -1;
    if (id >= 0) {
        out[0] = id;
        count = 1;
    } else {
        count = merge_piece(model, text, n, out);
    }
    if (n <= CACHE_BYTES && count > 0 && count <= CACHE_IDS) {
        cached->hash = hash;
        cached->length = (uint8_t)n;
        cached->count = (uint8_t)count;
        memcpy(cached->bytes, text, n);
        memcpy(cached->ids, out, count * sizeof(int32_t));
    }
    return count;
}

/* ---- Split grammar. Text is valid UTF-8 (Arrow strings). ---- */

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
    if (!width || (size_t)(end - at) < width) { /* not UTF-8: one byte, no class */
        *next = at + 1;
        return 0;
    }
    uint32_t cp = first & (0x7f >> width);
    for (size_t i = 1; i < width; ++i) {
        if ((at[i] & 0xc0) != 0x80) {
            *next = at + 1;
            return 0;
        }
        cp = cp << 6 | (at[i] & 0x3f);
    }
    *next = at + width;
    return cp < 0x110000 ? model->classes[cp] : 0;
}

/* Not a newline, letter or number: the optional lead character of a word. */
static int is_lead(unsigned cls) { return !(cls & (LETTER | NUMBER | NEWLINE)); }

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

static const uint8_t *contraction(const Model *model, const uint8_t *at, const uint8_t *end) {
    return model->contractions ? apostrophe(at, end) : at;
}

static const uint8_t *piece_end(const Model *model, const uint8_t *start, const uint8_t *end) {
    const uint8_t *after;
    unsigned first = class_at(model, start, end, &after);
    int lead = is_lead(first);
    if (model->style == LETTER_RUNS) {
        /* A contraction first, then an optional lead character and one run of letters. */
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
        Letters led = {after, after}, bare = {start, start};
        if (lead) {
            led = letters(model, after, end);
            if (led.lower > after)
                return contraction(model, led.lower, end);
        }
        if (first & (UPPERS | LOWERS)) {
            bare = letters(model, start, end);
            if (bare.lower > start)
                return contraction(model, bare.lower, end);
        }
        if (led.upper > after)
            return contraction(model, led.upper, end);
        if (bare.upper > start)
            return contraction(model, bare.upper, end);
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
    /* Whitespace: through the last newline of the run, else the run less its last character before a non space. */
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

/* Leftmost longest added token at or after at, NULL when none starts before end. */
static const uint8_t *next_added(const Model *model, const uint8_t *at, const uint8_t *end, const uint8_t **stop,
                                 int32_t *id) {
    for (; at < end; ++at) {
        if (!model->added_first[*at])
            continue;
        if (end - at >= 2) {
            unsigned bucket = at[0] << 8 | at[1];
            for (uint32_t k = model->added_buckets[bucket]; k < model->added_buckets[bucket + 1]; ++k) {
                uint32_t token = model->added_order[k];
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
    return NULL;
}

/* Encodes count rows of Arrow string buffers. An invalid row gets the rejection id when it is >= 0, every other row
   is cut at cap ids and gets eos when it is >= 0. lengths takes each row's id count. out must hold one id per text
   byte plus one per row. Returns the total, or -1 when scratch memory runs out. */
/* Marks the valid rows holding a code point NFC may change or compose (NFC_STOP), so only those need the
   normalizer; the others are already NFC. Returns how many it marked. */
int64_t native_bpe_nfc_rows(const Model *model, const int32_t *offsets, const uint8_t *text, const uint8_t *valid,
                            int64_t count, uint8_t *marks) {
    int64_t marked = 0;
    for (int64_t row = 0; row < count; ++row) {
        marks[row] = 0;
        if (valid && !(valid[row >> 3] >> (row & 7) & 1))
            continue;
        const uint8_t *at = text + offsets[row], *end = text + offsets[row + 1], *next;
        while (at < end) {
            if (*at < 0x80) {
                ++at;
            } else if (class_at(model, at, end, &next) & NFC_STOP) {
                marks[row] = 1;
                ++marked;
                break;
            } else {
                at = next;
            }
        }
    }
    return marked;
}

int64_t native_bpe_encode(Model *model, const int32_t *offsets, const uint8_t *text, const uint8_t *valid,
                          size_t count, int64_t cap, int32_t eos, int32_t rejection, int32_t *lengths, int32_t *out) {
    int64_t total = 0;
    if (cap < 0)
        cap = 0;
    for (size_t row = 0; row < count; ++row) {
        int64_t start = total;
        if (valid && !(valid[row / 8] >> (row % 8) & 1)) {
            if (rejection >= 0)
                out[total++] = rejection;
            lengths[row] = (int32_t)(total - start);
            continue;
        }
        const uint8_t *at = text + offsets[row], *end = text + offsets[row + 1];
        while (at < end && total - start < cap) {
            const uint8_t *stop = end;
            int32_t id = -1;
            const uint8_t *found = next_added(model, at, end, &stop, &id);
            const uint8_t *until = found ? found : end;
            while (at < until && total - start < cap) {
                const uint8_t *next = piece_end(model, at, until);
                int n = encode_piece(model, at, (size_t)(next - at), out + total);
                if (n < 0)
                    return -1;
                total += n;
                at = next;
            }
            if (found && total - start < cap) {
                out[total++] = id;
                at = stop;
            }
        }
        if (total - start > cap)
            total = start + cap;
        if (eos >= 0)
            out[total++] = eos;
        lengths[row] = (int32_t)(total - start);
    }
    return total;
}
