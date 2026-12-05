/* Page parallel decoder of a flat Parquet file of string columns into one arena, for the input load of a tokenization run.
 *
 * The caller walks the footer and the page headers (parquet_page_groups.py) and hands over a table of pages: where each
 * body starts, its compressed and uncompressed size, its value count and encoding, and the dictionary page of its
 * column chunk. A pool of threads pulls the data pages from one counter. A page is decompressed (Snappy, or stored) into
 * the thread's scratch and its values are copied into the arena as one Arrow string chunk: the value bytes without the
 * 4 byte lengths, and an int32 offsets array of the page's own. Every page gets its own place from one atomic bump, so
 * pages need no order and no page needs another's size. A page with a null, an encoding or a layout this does not read
 * stops the decode with NPQ_UNCOVERED and the caller reads the file another way. Every length read from the file is
 * checked against the buffer it indexes. Written from the Parquet format description and the Snappy format description. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { NPQ_OK = 0, NPQ_UNCOVERED = 1, NPQ_CORRUPT = 2, NPQ_FULL = 3, NPQ_IO = 4, NPQ_NOMEM = 5 };
enum { NPQ_PLAIN = 0, NPQ_PLAIN_DICTIONARY = 2, NPQ_RLE_DICTIONARY = 8 };
enum { NPQ_SLACK = 64, NPQ_ALIGN = 64 };

typedef struct {
    uint64_t body;         /* file offset of the page body, after its header */
    uint32_t compressed;   /* body bytes in the file */
    uint32_t uncompressed; /* body bytes once decompressed */
    uint32_t values;       /* the page's value count */
    int32_t encoding;
    int32_t codec;      /* 0 stored, 1 Snappy */
    int32_t max_def;    /* 0 for a required column, 1 for an optional one */
    int32_t dictionary; /* 1 for a dictionary page */
    int32_t dict_page;  /* a data page's dictionary page in the table, else -1 */
    int32_t levels;     /* the encoding of its definition levels, 3 for RLE */
    int32_t pad;
} npq_page;

typedef struct {
    uint64_t values_off; /* arena offset of the page's value bytes */
    uint64_t values_len;
    uint64_t offsets_off; /* arena offset of the page's values + 1 int32 offsets */
    uint32_t values;
    uint32_t pad;
} npq_out;

typedef struct {
    uint8_t *data;
    uint32_t *start; /* entry start in data, after its length */
    uint32_t *length;
    uint32_t count;
} npq_dict;

typedef struct {
    const uint8_t *file;
    uint64_t file_size;
    const npq_page *pages;
    size_t npages;
    uint8_t *arena;
    size_t cap;
    _Atomic size_t bump;
    npq_out *out;
    npq_dict *dicts;
    _Atomic size_t next;
    _Atomic int status;
    size_t scratch_cap;
} npq_job;

typedef struct {
    npq_job *job;
    uint8_t *scratch;
    uint32_t *index;
    size_t index_cap;
} npq_worker;

static inline uint32_t le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v; /* x86-64 and aarch64 are little endian */
}

/* ---- Snappy raw format -------------------------------------------------------------------------------------------- */

/* Decodes one raw Snappy block of exactly dlen output bytes into dst, which has NPQ_SLACK more writable bytes: copies
 * go in 16 byte steps and may run past the end of an element, the next element overwrites them. 0 on success. */
int npq_snappy_decode(const uint8_t *src, size_t n, uint8_t *dst, size_t dlen) {
    size_t at = 0;
    uint64_t want = 0;
    int shift = 0;
    for (;;) {
        if (at >= n || shift > 28) return -1;
        uint8_t b = src[at++];
        want |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) break;
        shift += 7;
    }
    if (want != dlen) return -1;
    const uint8_t *ip = src + at, *iend = src + n;
    uint8_t *op = dst, *oend = dst + dlen;
    while (ip < iend) {
        uint32_t tag = *ip++;
        size_t len, off;
        switch (tag & 3) {
        case 0:
            len = tag >> 2;
            if (len < 60) {
                len++;
            } else {
                size_t extra = len - 59;
                if ((size_t)(iend - ip) < extra) return -1;
                len = 0;
                for (size_t k = 0; k < extra; k++) len |= (size_t)ip[k] << (8 * k);
                ip += extra;
                len++;
            }
            if (len > (size_t)(iend - ip) || len > (size_t)(oend - op)) return -1;
            if (len <= 16 && (size_t)(iend - ip) >= 16) memcpy(op, ip, 16);
            else memcpy(op, ip, len);
            ip += len;
            op += len;
            continue;
        case 1:
            if (ip >= iend) return -1;
            len = 4 + ((tag >> 2) & 7);
            off = ((size_t)(tag >> 5) << 8) | *ip++;
            break;
        case 2:
            if (iend - ip < 2) return -1;
            len = 1 + (tag >> 2);
            off = (size_t)ip[0] | ((size_t)ip[1] << 8);
            ip += 2;
            break;
        default:
            if (iend - ip < 4) return -1;
            len = 1 + (tag >> 2);
            off = le32(ip);
            ip += 4;
            break;
        }
        if (off == 0 || off > (size_t)(op - dst) || len > (size_t)(oend - op)) return -1;
        const uint8_t *from = op - off;
        if (off >= 16) {
            for (size_t k = 0; k < len; k += 16) memcpy(op + k, from + k, 16);
        } else if (off >= 8) {
            for (size_t k = 0; k < len; k += 8) memcpy(op + k, from + k, 8);
        } else {
            for (size_t k = 0; k < len; k++) op[k] = from[k];
        }
        op += len;
    }
    return op == oend ? 0 : -1;
}

/* ---- RLE and bit packed hybrid ------------------------------------------------------------------------------------ */

/* n values of bit width bw (0 to 32) from [p, end) into dst; the bytes used, or -1. */
static long hybrid_decode(const uint8_t *p, const uint8_t *end, int bw, uint32_t n, uint32_t *dst) {
    const uint8_t *start = p;
    uint32_t done = 0;
    uint64_t mask = bw == 32 ? 0xffffffffu : ((1ull << bw) - 1);
    while (done < n) {
        uint64_t header = 0;
        int shift = 0;
        for (;;) {
            if (p >= end || shift > 28) return -1;
            uint8_t b = *p++;
            header |= (uint64_t)(b & 0x7f) << shift;
            if (!(b & 0x80)) break;
            shift += 7;
        }
        if (header & 1) { /* bit packed: groups of 8 values */
            uint64_t groups = header >> 1;
            uint64_t take = groups * 8 < n - done ? groups * 8 : n - done;
            uint64_t need = (take * (uint64_t)bw + 7) / 8;
            if (need > (uint64_t)(end - p)) return -1;
            uint64_t buf = 0;
            int bits = 0;
            const uint8_t *q = p;
            for (uint64_t k = 0; k < take; k++) {
                while (bits < bw) {
                    buf |= (uint64_t)*q++ << bits;
                    bits += 8;
                }
                dst[done++] = (uint32_t)(buf & mask);
                buf >>= bw;
                bits -= bw;
            }
            p += groups * (uint64_t)bw < (uint64_t)(end - p) ? groups * (uint64_t)bw : (uint64_t)(end - p);
        } else { /* run */
            uint64_t count = header >> 1;
            int width = (bw + 7) / 8;
            if (width > end - p) return -1;
            uint32_t value = 0;
            for (int k = 0; k < width; k++) value |= (uint32_t)p[k] << (8 * k);
            p += width;
            if (value > mask) return -1;
            uint64_t take = count < n - done ? count : n - done;
            for (uint64_t k = 0; k < take; k++) dst[done++] = value;
        }
    }
    return (long)(p - start);
}

/* ---- pages --------------------------------------------------------------------------------------------------------- */

static int set_status(npq_job *job, int status) {
    int none = NPQ_OK;
    atomic_compare_exchange_strong(&job->status, &none, status);
    return status;
}

/* The page's bytes once decompressed: in the file for a stored page, else in ``scratch`` (uncompressed + NPQ_SLACK). */
static int page_bytes(npq_job *job, const npq_page *page, uint8_t *scratch, const uint8_t **data) {
    if (page->body > job->file_size || page->compressed > job->file_size - page->body) return NPQ_CORRUPT;
    const uint8_t *body = job->file + page->body;
    if (page->codec == 0) {
        if (page->compressed != page->uncompressed) return NPQ_CORRUPT;
        *data = body;
        return NPQ_OK;
    }
    if (page->codec != 1) return NPQ_UNCOVERED;
    if (npq_snappy_decode(body, page->compressed, scratch, page->uncompressed)) return NPQ_CORRUPT;
    *data = scratch;
    return NPQ_OK;
}

/* A dictionary page: PLAIN entries, each a 4 byte length and its bytes. Kept in memory of its own for the data pages. */
static int decode_dictionary(npq_job *job, size_t k, uint8_t *scratch) {
    const npq_page *page = &job->pages[k];
    if (page->encoding != NPQ_PLAIN && page->encoding != NPQ_PLAIN_DICTIONARY) return NPQ_UNCOVERED;
    npq_dict *dict = &job->dicts[k];
    dict->data = malloc((size_t)page->uncompressed + NPQ_SLACK);
    dict->start = malloc(((size_t)page->values + 1) * sizeof(uint32_t));
    dict->length = malloc(((size_t)page->values + 1) * sizeof(uint32_t));
    if (!dict->data || !dict->start || !dict->length) return NPQ_NOMEM;
    const uint8_t *bytes;
    int status = page_bytes(job, page, dict->data, &bytes);
    if (status) return status;
    if (bytes != dict->data) memcpy(dict->data, bytes, page->uncompressed);
    size_t at = 0;
    for (uint32_t i = 0; i < page->values; i++) {
        if (page->uncompressed - at < 4) return NPQ_CORRUPT;
        uint32_t length = le32(dict->data + at);
        at += 4;
        if (length > page->uncompressed - at) return NPQ_CORRUPT;
        dict->start[i] = (uint32_t)at;
        dict->length[i] = length;
        at += length;
    }
    if (at != page->uncompressed) return NPQ_CORRUPT;
    dict->count = page->values;
    (void)scratch;
    return NPQ_OK;
}

static int place(npq_job *job, size_t total, uint32_t values, npq_out *out, uint8_t **bytes, int32_t **offsets) {
    size_t value_room = (total + NPQ_ALIGN - 1) & ~(size_t)(NPQ_ALIGN - 1);
    size_t offset_room = (((size_t)values + 1) * 4 + NPQ_ALIGN - 1) & ~(size_t)(NPQ_ALIGN - 1);
    if (total > INT32_MAX || value_room > job->cap || offset_room > job->cap) return NPQ_FULL;
    size_t at = atomic_fetch_add(&job->bump, value_room + offset_room);
    if (at > job->cap || value_room + offset_room > job->cap - at) return NPQ_FULL;
    out->values_off = at;
    out->values_len = total;
    out->offsets_off = at + value_room;
    out->values = values;
    *bytes = job->arena + at;
    *offsets = (int32_t *)(job->arena + at + value_room);
    return NPQ_OK;
}

static int decode_data_page(npq_worker *w, size_t k) {
    npq_job *job = w->job;
    const npq_page *page = &job->pages[k];
    const uint8_t *p;
    int status = page_bytes(job, page, w->scratch, &p);
    if (status) return status;
    const uint8_t *end = p + page->uncompressed;
    uint32_t n = page->values;
    if (n == 0) return NPQ_CORRUPT;
    if (page->max_def > 0) { /* definition levels: a 4 byte length, then hybrid runs of bit width 1, all of them 1 */
        if (page->levels != 3) return NPQ_UNCOVERED;
        if (end - p < 4) return NPQ_CORRUPT;
        uint32_t length = le32(p);
        p += 4;
        if (length > (size_t)(end - p)) return NPQ_CORRUPT;
        if (w->index_cap < n) {
            uint32_t *grown = realloc(w->index, (size_t)n * sizeof(uint32_t));
            if (!grown) return NPQ_NOMEM;
            w->index = grown;
            w->index_cap = n;
        }
        if (hybrid_decode(p, p + length, 1, n, w->index) < 0) return NPQ_CORRUPT;
        for (uint32_t i = 0; i < n; i++)
            if (w->index[i] != 1) return NPQ_UNCOVERED; /* a null */
        p += length;
    }
    uint8_t *bytes;
    int32_t *offsets;
    npq_out *out = &job->out[k];
    if (page->encoding == NPQ_PLAIN) {
        size_t body = (size_t)(end - p);
        if (body < (size_t)n * 4) return NPQ_CORRUPT;
        size_t total = body - (size_t)n * 4;
        if ((status = place(job, total, n, out, &bytes, &offsets))) return status;
        size_t written = 0;
        offsets[0] = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (end - p < 4) return NPQ_CORRUPT;
            uint32_t length = le32(p);
            p += 4;
            if (length > (size_t)(end - p) || length > total - written) return NPQ_CORRUPT;
            memcpy(bytes + written, p, length);
            p += length;
            written += length;
            offsets[i + 1] = (int32_t)written;
        }
        return p == end && written == total ? NPQ_OK : NPQ_CORRUPT;
    }
    if (page->encoding == NPQ_PLAIN_DICTIONARY || page->encoding == NPQ_RLE_DICTIONARY) {
        if (page->dict_page < 0 || !job->dicts[page->dict_page].data) return NPQ_CORRUPT;
        const npq_dict *dict = &job->dicts[page->dict_page];
        if (p >= end) return NPQ_CORRUPT;
        int bw = *p++;
        if (bw > 32) return NPQ_CORRUPT;
        if (w->index_cap < n) {
            uint32_t *grown = realloc(w->index, (size_t)n * sizeof(uint32_t));
            if (!grown) return NPQ_NOMEM;
            w->index = grown;
            w->index_cap = n;
        }
        if (hybrid_decode(p, end, bw, n, w->index) < 0) return NPQ_CORRUPT;
        size_t total = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (w->index[i] >= dict->count) return NPQ_CORRUPT;
            total += dict->length[w->index[i]];
        }
        if ((status = place(job, total, n, out, &bytes, &offsets))) return status;
        size_t written = 0;
        offsets[0] = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t entry = w->index[i];
            memcpy(bytes + written, dict->data + dict->start[entry], dict->length[entry]);
            written += dict->length[entry];
            offsets[i + 1] = (int32_t)written;
        }
        return NPQ_OK;
    }
    return NPQ_UNCOVERED;
}

static void *work(void *argument) {
    npq_worker *w = argument;
    npq_job *job = w->job;
    for (;;) {
        size_t k = atomic_fetch_add(&job->next, 1);
        if (k >= job->npages || atomic_load(&job->status)) break;
        if (job->pages[k].dictionary) continue;
        int status = decode_data_page(w, k);
        if (status) {
            set_status(job, status);
            break;
        }
    }
    return NULL;
}

static int worker_open(npq_worker *w, npq_job *job) {
    w->job = job;
    w->scratch = malloc(job->scratch_cap);
    w->index = NULL;
    w->index_cap = 0;
    return w->scratch ? NPQ_OK : NPQ_NOMEM;
}

static void worker_close(npq_worker *w) {
    free(w->scratch);
    free(w->index);
}

/* Decodes the table of pages of the file at ``path`` into ``arena`` (``cap`` bytes) and ``out`` (one entry per page) on
 * ``threads`` threads. ``used`` receives the arena bytes taken. An NPQ status, 0 on success. */
int npq_decode(const char *path, const npq_page *pages, size_t npages, uint8_t *arena, size_t cap, npq_out *out,
               int threads, size_t *used) {
    if (threads < 1) threads = 1;
    if (threads > 256) threads = 256;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NPQ_IO;
    struct stat info;
    if (fstat(fd, &info) || info.st_size <= 0) {
        close(fd);
        return NPQ_IO;
    }
    void *map = mmap(NULL, (size_t)info.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return NPQ_IO;
    npq_job job = {.file = map, .file_size = (uint64_t)info.st_size, .pages = pages, .npages = npages, .arena = arena,
                   .cap = cap, .out = out};
    atomic_init(&job.bump, 0);
    atomic_init(&job.next, 0);
    atomic_init(&job.status, NPQ_OK);
    for (size_t k = 0; k < npages; k++)
        if (pages[k].uncompressed + (size_t)NPQ_SLACK > job.scratch_cap) job.scratch_cap = pages[k].uncompressed + NPQ_SLACK;
    job.dicts = calloc(npages ? npages : 1, sizeof(npq_dict));
    npq_worker *workers = calloc((size_t)threads, sizeof(npq_worker));
    pthread_t *ids = calloc((size_t)threads, sizeof(pthread_t));
    int status = job.dicts && workers && ids ? NPQ_OK : NPQ_NOMEM;
    int opened = 0;
    for (; !status && opened < threads; opened++) status = worker_open(&workers[opened], &job);
    for (size_t k = 0; !status && k < npages; k++) /* the dictionary pages first, they are small */
        if (pages[k].dictionary) status = decode_dictionary(&job, k, workers[0].scratch);
    int started = 0;
    if (!status) {
        for (int t = 1; t < threads; t++) {
            if (pthread_create(&ids[t], NULL, work, &workers[t])) break;
            started++;
        }
        work(&workers[0]);
        for (int t = 1; t <= started; t++) pthread_join(ids[t], NULL);
        status = atomic_load(&job.status);
    }
    *used = atomic_load(&job.bump);
    for (int t = 0; t < opened; t++) worker_close(&workers[t]);
    if (job.dicts)
        for (size_t k = 0; k < npages; k++) {
            free(job.dicts[k].data);
            free(job.dicts[k].start);
            free(job.dicts[k].length);
        }
    free(job.dicts);
    free(workers);
    free(ids);
    munmap(map, (size_t)info.st_size);
    return status;
}
