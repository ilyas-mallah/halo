#include "native_bpe.h"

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
    if (!length) /* the buffer may still be unallocated: memcpy reads neither side of an empty run */
        return 1;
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

