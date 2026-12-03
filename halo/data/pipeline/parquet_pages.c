// The pages of one Parquet BYTE_ARRAY column chunk: compact thrift page headers, Snappy or no codec, PLAIN and
// dictionary values, definition levels of an optional column. Every read is bounds checked; bad input returns an error.
#include <stdint.h>
#include <string.h>

// The one call of snappy-c.h, declared here since an image may carry the library without its header.
extern int snappy_uncompress(const char *compressed, size_t length, char *out, size_t *out_length);

typedef struct {
    const uint8_t *at, *end;
} Cursor;

typedef struct {
    int32_t kind, raw, compressed, crc, rows, encoding, levels, has_crc;
} Header;

static int take(Cursor *c, size_t n) {
    if (n > (size_t)(c->end - c->at))
        return 0;
    c->at += n;
    return 1;
}

static int varint(Cursor *c, uint64_t *value) {
    *value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
        if (!take(c, 1))
            return 0;
        uint8_t byte = c->at[-1];
        *value |= (uint64_t)(byte & 127) << shift;
        if (!(byte & 128))
            return 1;
    }
    return 0;
}

static int zigzag(Cursor *c, int32_t *value) {
    uint64_t n;
    if (!varint(c, &n) || n > UINT32_MAX)
        return 0;
    *value = (int32_t)(n >> 1) ^ -(int32_t)(n & 1);
    return 1;
}

// The next field's compact type, 0 at the struct's end, -1 on bad input; *id carries the field id delta.
static int field(Cursor *c, int32_t *id) {
    if (!take(c, 1))
        return -1;
    uint8_t byte = c->at[-1];
    if (!byte)
        return 0;
    if (byte >> 4)
        *id += byte >> 4;
    else if (!zigzag(c, id))
        return -1;
    return *id > 0 && *id <= INT16_MAX && (byte & 15) ? byte & 15 : -1;
}

static int skip(Cursor *c, int type, unsigned depth) {
    uint64_t n;
    if (!depth)
        return 0;
    switch (type) {
    case 1: case 2:
        return 1;
    case 3:
        return take(c, 1);
    case 4: case 5: case 6:
        return varint(c, &n);
    case 7:
        return take(c, 8);
    case 8:
        return varint(c, &n) && n <= (uint64_t)(c->end - c->at) && take(c, (size_t)n);
    case 9: case 10: {
        if (!take(c, 1))
            return 0;
        uint8_t spec = c->at[-1];
        n = spec >> 4;
        if ((n == 15 && !varint(c, &n)) || n > (uint64_t)(c->end - c->at))
            return 0;
        while (n--)
            if ((spec & 15) <= 2 ? !take(c, 1) : !skip(c, spec & 15, depth - 1))
                return 0;
        return 1;
    }
    case 11: {
        if (!varint(c, &n) || n > (uint64_t)(c->end - c->at) || (n && !take(c, 1)))
            return 0;
        uint8_t spec = n ? c->at[-1] : 0;
        while (n--)
            for (int part = 0; part < 2; ++part) {
                int t = part ? spec & 15 : spec >> 4;
                if (t <= 2 ? !take(c, 1) : !skip(c, t, depth - 1))
                    return 0;
            }
        return 1;
    }
    case 12: {
        int32_t id = 0;
        while ((type = field(c, &id)) > 0)
            if (!skip(c, type, depth - 1))
                return 0;
        return type == 0;
    }
    default:
        return 0;
    }
}

// A struct whose fields 1 to count are all i32 and present; later fields are skipped.
static int ints(Cursor *c, int32_t **out, int count) {
    int32_t id = 0;
    unsigned seen = 0;
    int type;
    while ((type = field(c, &id)) > 0) {
        if (id > count) {
            if (!skip(c, type, 16))
                return 0;
            continue;
        }
        unsigned bit = 1u << (id - 1);
        if ((seen & bit) || type != 5 || !zigzag(c, out[id - 1]))
            return 0;
        seen |= bit;
    }
    return type == 0 && seen == (1u << count) - 1;
}

// A PageHeader's length in bytes, or 0. Kind 0 is a v1 data page, kind 2 a dictionary page; any other kind fails.
size_t pq_header(const uint8_t *bytes, size_t size, Header *h) {
    Cursor c = {bytes, bytes + size};
    int32_t id = 0, repetition;
    unsigned seen = 0;
    int type;
    memset(h, 0, sizeof *h);
    while ((type = field(&c, &id)) > 0) {
        unsigned bit = id <= 8 ? 1u << (id - 1) : 0;
        if (seen & bit)
            return 0;
        seen |= bit;
        if (id <= 4) {
            int32_t *out[] = {&h->kind, &h->raw, &h->compressed, &h->crc};
            if (type != 5 || !zigzag(&c, out[id - 1]))
                return 0;
        } else if (id == 5 || id == 7) {
            int32_t *out[] = {&h->rows, &h->encoding, &h->levels, &repetition};
            if (type != 12 || !ints(&c, out, id == 5 ? 4 : 2))
                return 0;
        } else if (!skip(&c, type, 16))
            return 0;
    }
    unsigned expected = h->kind == 0 ? 0x17u : h->kind == 2 ? 0x47u : 0u;
    if (type || !expected || (seen & ~8u) != expected || h->rows <= 0 || h->raw < 0 || h->compressed < 0)
        return 0;
    h->has_crc = (seen & 8u) != 0;
    return (size_t)(c.at - bytes);
}

static uint32_t little(const uint8_t *bytes, unsigned count) {
    uint32_t n = 0;
    for (unsigned i = 0; i < count; ++i)
        n |= (uint32_t)bytes[i] << (8 * i);
    return n;
}

// The RLE and bit packed hybrid: count values of width bits into out, which must use the whole of c.
static int hybrid(Cursor c, unsigned width, uint32_t count, uint32_t *out) {
    uint64_t mask = (UINT64_C(1) << width) - 1, header;
    while (count) {
        if (!varint(&c, &header) || header < 2)
            return 0;
        uint64_t run = header >> 1;
        if (header & 1) {
            if (run > ((uint64_t)count + 7) / 8)
                return 0;
            const uint8_t *src = c.at;
            if (!take(&c, (size_t)run * width))
                return 0;
            uint32_t n = run * 8 > count ? count : (uint32_t)(run * 8);
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t bit = (uint64_t)i * width, value = 0;
                unsigned shift = bit % 8, bytes = (width + shift + 7) / 8;
                for (unsigned k = 0; k < bytes; ++k)
                    value |= (uint64_t)src[bit / 8 + k] << (8 * k);
                *out++ = (uint32_t)((value >> shift) & mask);
            }
            count -= n;
        } else {
            unsigned bytes = (width + 7) / 8;
            if (run > count || !take(&c, bytes) || little(c.at - bytes, bytes) > mask)
                return 0;
            for (uint32_t value = little(c.at - bytes, bytes), i = 0; i < run; ++i)
                *out++ = value;
            count -= (uint32_t)run;
        }
    }
    return c.at == c.end;
}

// Decodes one page of rows values. With levels, they get each row's definition level (0 is null). With indices, they
// get each row's dictionary index (0 for a null) and the call returns 0; else offsets get the PLAIN strings, moved
// to the front of raw, and the call returns their byte count. Any failure returns -1.
int64_t pq_page(const uint8_t *page, size_t size, int codec, uint8_t *raw, size_t raw_size, uint32_t rows,
                uint32_t *levels, uint32_t *indices, int32_t *offsets) {
    size_t length = raw_size;
    if (codec == 1) {
        if (snappy_uncompress((const char *)page, size, (char *)raw, &length) != 0 || length != raw_size)
            return -1;
    } else if (codec != 0 || size != raw_size)
        return -1;
    else if (size)
        memcpy(raw, page, size);
    Cursor c = {raw, raw + raw_size};
    uint32_t present = rows;
    if (levels) {
        if (!take(&c, 4))
            return -1;
        const uint8_t *start = c.at;
        if (!take(&c, little(start - 4, 4)) || !hybrid((Cursor){start, c.at}, 1, rows, levels))
            return -1;
        present = 0;
        for (uint32_t i = 0; i < rows; ++i)
            present += levels[i];
    }
    if (indices) {
        if (!take(&c, 1) || c.at[-1] > 32 || !hybrid(c, c.at[-1], present, indices))
            return -1;
        for (uint32_t i = rows, k = present; levels && i--;)
            indices[i] = levels[i] ? indices[--k] : 0;
        return 0;
    }
    int64_t used = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        offsets[i] = (int32_t)used;
        if (levels && !levels[i])
            continue;
        if (!take(&c, 4))
            return -1;
        uint32_t n = little(c.at - 4, 4);
        if (!take(&c, n))
            return -1;
        memmove(raw + used, c.at - n, n);
        used += n;
    }
    offsets[rows] = (int32_t)used;
    return c.at == c.end ? used : -1;
}
