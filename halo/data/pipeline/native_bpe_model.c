#include "native_bpe.h"

void native_bpe_free(Model *model) {
    free(model->byte_pairs);
    free(model->merges);
    free(model->words);
    free(model);
}
enum { BYTE_IDS, MERGES, SPELLINGS, WORD_OFFSETS, WORD_IDS, ADDED_TEXT, ADDED_OFFSETS, ADDED_IDS, BUCKETS, SINGLE };
enum { MERGE_COUNT, WORD_COUNT, ADDED_COUNT };

Model *native_bpe_open(const void *const *t, const int64_t *n, const uint8_t *classes) {
    Model *model = calloc(1, sizeof(*model));
    if (!model)
        return NULL;
    const int32_t *merges = t[MERGES], *word_ids = t[WORD_IDS];
    const uint32_t *word_offsets = t[WORD_OFFSETS];
    *model = (Model){.classes = classes, .spellings = t[SPELLINGS], .added_single = t[SINGLE],
                     .added_buckets = t[BUCKETS], .added_offsets = t[ADDED_OFFSETS],
                     .added_ids = t[ADDED_IDS], .added_text = t[ADDED_TEXT]};
    memcpy(model->byte_ids, t[BYTE_IDS], sizeof(model->byte_ids));
    model->ascii_runs = (classes[' '] & (LETTER | NUMBER | SPACE | NEWLINE)) == SPACE;
    for (unsigned c = 0; c < 0x80; ++c) {
        unsigned want = c >= 'A' && c <= 'Z' ? UPPERS : c >= 'a' && c <= 'z' ? LOWERS : 0;
        model->ascii_runs &= (classes[c] & (UPPERS | LOWERS)) == want;
        if (want)
            model->ascii_runs &= (classes[c] & (LETTER | NUMBER | SPACE | NEWLINE)) == LETTER;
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
