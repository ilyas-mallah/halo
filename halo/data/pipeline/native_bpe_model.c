#include "native_bpe.h"

void native_bpe_free(Model *model) {
    free(model->merges);
    free(model->words);
    free(model);
}
enum { BYTE_IDS, MERGES, SPELLINGS, WORD_OFFSETS, WORD_IDS, ADDED_TEXT, ADDED_OFFSETS, ADDED_IDS, BUCKETS, SINGLE };
enum { MERGE_COUNT, WORD_COUNT, ADDED_COUNT, STYLE, CONTRACTIONS, MAX_DIGITS };

Model *native_bpe_open(const void *const *t, const int64_t *n, const uint8_t *classes) {
    Model *model = calloc(1, sizeof(*model));
    if (!model)
        return NULL;
    const int32_t *merges = t[MERGES], *word_ids = t[WORD_IDS];
    const uint32_t *word_offsets = t[WORD_OFFSETS];
    *model = (Model){.classes = classes, .style = (int)n[STYLE], .contractions = (int)n[CONTRACTIONS],
                     .max_digits = (int)n[MAX_DIGITS], .spellings = t[SPELLINGS], .added_single = t[SINGLE],
                     .added_buckets = t[BUCKETS], .added_offsets = t[ADDED_OFFSETS],
                     .added_ids = t[ADDED_IDS], .added_text = t[ADDED_TEXT]};
    memcpy(model->byte_ids, t[BYTE_IDS], sizeof(model->byte_ids));
    size_t merge_size = table_size((size_t)n[MERGE_COUNT]);
    model->merge_mask = merge_size - 1;
    model->merges = malloc(merge_size * sizeof(Merge));
    if (!model->merges)
        goto fail;
    for (int64_t i = 0; i < n[ADDED_COUNT]; ++i)
        model->added_first[model->added_text[model->added_offsets[i]]] = 1;
    memset(model->merges, -1, merge_size * sizeof(Merge)); /* rank -1 marks a free slot */
    for (int64_t rank = 0; rank < n[MERGE_COUNT]; ++rank) {
        uint64_t key = pair_key(merges[3 * rank], merges[3 * rank + 1]);
        size_t slot = mix(key) & model->merge_mask;
        while (model->merges[slot].rank >= 0 && model->merges[slot].key != key)
            slot = (slot + 1) & model->merge_mask;
        model->merges[slot] = (Merge){key, (int32_t)rank, merges[3 * rank + 2]}; /* a repeated pair: its last rank */
    }
    if (n[WORD_COUNT]) {
        size_t word_size = table_size((size_t)n[WORD_COUNT]);
        model->word_mask = word_size - 1;
        model->words = calloc(word_size, sizeof(Word));
        if (!model->words)
            goto fail;
        for (int64_t i = 0; i < n[WORD_COUNT]; ++i) {
            uint32_t start = word_offsets[i], length = word_offsets[i + 1] - start;
            uint32_t hash = hash_bytes(model->spellings + start, length);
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
