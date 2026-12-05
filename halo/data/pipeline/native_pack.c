#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t length, index;
} Unit;

/* Longest first; equal lengths keep their order, as the stable descending sort of TRL's packer does. */
static int longest_first(const void *left, const void *right) {
    const Unit *a = left, *b = right;
    if (a->length != b->length)
        return a->length < b->length ? 1 : -1;
    return (a->index > b->index) - (a->index < b->index);
}

static void mark(uint64_t *words, uint64_t *summary, int32_t space) {
    words[space >> 6] |= UINT64_C(1) << (space & 63);
    summary[space >> 12] |= UINT64_C(1) << ((space >> 6) & 63);
}
static void unmark(uint64_t *words, uint64_t *summary, int32_t space) {
    words[space >> 6] &= ~(UINT64_C(1) << (space & 63));
    if (!words[space >> 6])
        summary[space >> 12] &= ~(UINT64_C(1) << ((space >> 6) & 63));
}
/* The smallest marked space of at least `space`; the top space is always marked, so there is one. */
static int32_t next_marked(const uint64_t *words, const uint64_t *summary, int32_t space) {
    size_t word = (size_t)space >> 6;
    uint64_t found = words[word] & (~UINT64_C(0) << (space & 63));
    if (found)
        return (int32_t)(word << 6 | (size_t)__builtin_ctzll(found));
    size_t from = word + 1, block = from >> 6;
    found = summary[block] & (~UINT64_C(0) << (from & 63));
    while (!found)
        found = summary[++block];
    word = block << 6 | (size_t)__builtin_ctzll(found);
    return (int32_t)(word << 6 | (size_t)__builtin_ctzll(words[word]));
}

enum { MAX_SEQ_LENGTH = 1 << 20 };

/* Best fit decreasing over `count` documents of `lengths` (1 to seq_length tokens, ids at `units[i]`), the bins
 * TRL's `_pack_bfd` builds and in its order: bin by bin, a bin's documents in the order they were placed. The ids go
 * to `out_ids`, each document's length to `out_lengths` in that order, and the number of documents of each bin to
 * `bin_units`. Returns the bin count, or -1 when the scratch cannot be allocated or seq_length is out of range. */
int64_t native_pack_bfd(const int32_t *const *units, const int32_t *lengths, int64_t count, int32_t seq_length,
                        int32_t *out_ids, int32_t *out_lengths, int32_t *bin_units) {
    if (seq_length < 1 || seq_length > MAX_SEQ_LENGTH || count < 1)
        return -1;
    size_t words = ((size_t)seq_length >> 6) + 1, blocks = (words >> 6) + 1, n = (size_t)count;
    size_t spaces = (size_t)seq_length + 1;
    Unit *order = malloc(n * sizeof(Unit));
    int32_t *lists = malloc((5 * n + 2 * spaces) * sizeof(int32_t));
    uint64_t *marked = calloc(words + blocks, sizeof(uint64_t));
    if (!order || !lists || !marked) {
        free(order), free(lists), free(marked);
        return -1;
    }
    int32_t *next_bin = lists, *first = lists + n, *last = lists + 2 * n, *next_unit = lists + 3 * n;
    int32_t *units_in = lists + 4 * n, *head = lists + 5 * n, *tail = head + spaces;
    uint64_t *summary = marked + words;
    memset(head, -1, 2 * spaces * sizeof(int32_t));
    for (size_t i = 0; i < n; ++i)
        order[i] = (Unit){lengths[i], (int32_t)i};
    qsort(order, n, sizeof(Unit), longest_first);
    mark(marked, summary, seq_length);  // a new bin is always available

    int32_t bins = 0;
    for (size_t i = 0; i < n; ++i) {
        int32_t length = order[i].length, unit = order[i].index;
        int32_t space = next_marked(marked, summary, length), bin;
        if (space < seq_length) {
            bin = head[space];
            if ((head[space] = next_bin[bin]) < 0)
                unmark(marked, summary, space);
            next_unit[last[bin]] = unit;
        } else {
            bin = bins++;
            first[bin] = unit;
            units_in[bin] = 0;
        }
        last[bin] = unit;
        next_unit[unit] = -1;
        units_in[bin]++;
        if ((space -= length) > 0) {
            next_bin[bin] = -1;
            if (head[space] < 0)
                head[space] = bin;
            else
                next_bin[tail[space]] = bin;
            tail[space] = bin;
            mark(marked, summary, space);
        }
    }
    for (int32_t bin = 0, k = 0; bin < bins; ++bin) {
        bin_units[bin] = units_in[bin];
        for (int32_t unit = first[bin]; unit >= 0; unit = next_unit[unit], ++k) {
            memcpy(out_ids, units[unit], (size_t)lengths[unit] * sizeof(int32_t));
            out_ids += lengths[unit];
            out_lengths[k] = lengths[unit];
        }
    }
    free(order), free(lists), free(marked);
    return bins;
}
