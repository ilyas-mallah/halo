#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

/* Best fit decreasing over `count` documents of `lengths` (1 to seq_length tokens), the bins TRL's `_pack_bfd` builds and
 * in its order: bin by bin, a bin's documents in the order they were placed. `order_out` gets the documents in that order
 * and `bin_units` the number of documents of each bin. Returns the bin count, or -1 when the scratch cannot be allocated or
 * seq_length is out of range. */
int64_t native_pack_plan(const int32_t *lengths, int64_t count, int32_t seq_length, int32_t *order_out,
                         int32_t *bin_units) {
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
        for (int32_t unit = first[bin]; unit >= 0; unit = next_unit[unit], ++k)
            order_out[k] = unit;
    }
    free(order), free(lists), free(marked);
    return bins;
}

/* The plan of `native_pack_plan` and the copy of the documents it orders: the ids to `out_ids`, each document's length to
 * `out_lengths`, the documents of each bin to `bin_units`; `units[i]` is document i's ids. */
int64_t native_pack_bfd(const int32_t *const *units, const int32_t *lengths, int64_t count, int32_t seq_length,
                        int32_t *out_ids, int32_t *out_lengths, int32_t *bin_units) {
    int32_t *order = count > 0 ? malloc((size_t)count * sizeof(int32_t)) : NULL;
    if (!order)
        return -1;
    int64_t bins = native_pack_plan(lengths, count, seq_length, order, bin_units);
    if (bins >= 0)
        for (int64_t k = 0; k < count; ++k) {
            int32_t unit = order[k];
            memcpy(out_ids, units[unit], (size_t)lengths[unit] * sizeof(int32_t));
            out_ids += lengths[unit];
            out_lengths[k] = lengths[unit];
        }
    free(order);
    return bins;
}

static int write_all(int fd, const char *buffer, size_t bytes, int64_t at) {
    while (bytes) {
        ssize_t done = pwrite(fd, buffer, bytes, (off_t)at);
        if (done < 0) {
            if (errno == EINTR)
                continue;
            return -errno;
        }
        buffer += done, bytes -= (size_t)done, at += done;
    }
    return 0;
}

/* The documents of the bins of one plan, copied in the plan's order into one staging buffer of `tokens` ids and written
 * with pwrite: bin b's ids go to byte `bin_pos[b]` of the file, and a run of bins whose positions follow each other is one
 * write. `order` is the plan's (indices into `units` and `lengths`, the arrays of the window). Returns 0, or a negative
 * errno, or -ENOMEM. */
int64_t native_pack_write(int fd, const int32_t *const *units, const int32_t *lengths, const int32_t *order,
                          const int32_t *bin_units, int64_t bins, const int64_t *bin_pos, int64_t tokens) {
    int32_t *stage = malloc((size_t)(tokens > 0 ? tokens : 1) * sizeof(int32_t));
    if (!stage)
        return -ENOMEM;
    int64_t k = 0, staged = 0, run_from = 0, run_at = bins ? bin_pos[0] : 0;
    int rc = 0;
    for (int64_t bin = 0; bin < bins && !rc; ++bin) {
        if (bin_pos[bin] != run_at + (staged - run_from) * 4) {  // this bin does not follow the last one in the file
            rc = write_all(fd, (const char *)(stage + run_from), (size_t)(staged - run_from) * 4, run_at);
            run_from = staged, run_at = bin_pos[bin];
        }
        for (int32_t u = 0; u < bin_units[bin]; ++u, ++k) {
            int32_t unit = order[k];
            memcpy(stage + staged, units[unit], (size_t)lengths[unit] * sizeof(int32_t));
            staged += lengths[unit];
        }
    }
    if (!rc && staged > run_from)
        rc = write_all(fd, (const char *)(stage + run_from), (size_t)(staged - run_from) * 4, run_at);
    free(stage);
    return rc;
}

/* The documents of the bins of one plan copied in the plan's order straight into a shared file mapping: bin b's ids go to byte
 * `bin_pos[b]` from `dest`, the mapping's start. The pages are the file's own, so no write call and no staging buffer. */
void native_pack_copy(char *dest, const int32_t *const *units, const int32_t *lengths, const int32_t *order,
                      const int32_t *bin_units, int64_t bins, const int64_t *bin_pos) {
    int64_t k = 0;
    for (int64_t bin = 0; bin < bins; ++bin) {
        int32_t *out = (int32_t *)(dest + bin_pos[bin]);
        for (int32_t u = 0; u < bin_units[bin]; ++u, ++k) {
            int32_t unit = order[k];
            memcpy(out, units[unit], (size_t)lengths[unit] * sizeof(int32_t));
            out += lengths[unit];
        }
    }
}
