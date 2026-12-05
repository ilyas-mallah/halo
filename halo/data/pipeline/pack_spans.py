"""Gather token spans directly into the buffers for best fit decreasing packs."""

from collections import defaultdict, deque
from operator import itemgetter

import numpy as np
import pyarrow as pa
from trl.data_utils import _SegmentTree

_Span = tuple[int, int, int]  # chunk, start in its child array, length


def _best_fit_bins(spans: list[_Span], seq_length: int) -> list[list[_Span]]:
    # Equal lengths keep document and fragment order. Equal free spaces use the oldest available bin.
    spans.sort(key=itemgetter(2), reverse=True)
    remaining = _SegmentTree(seq_length)
    remaining.add(seq_length)
    available: dict[int, deque[list[_Span]]] = defaultdict(deque)
    bins: list[list[_Span]] = []
    for span in spans:
        length = span[2]
        space = remaining.search(length)
        if space == seq_length:
            packed: list[_Span] = []
            bins.append(packed)
        else:
            queue = available[space]
            packed = queue.popleft()
            if not queue:
                remaining.remove(space)
        packed.append(span)
        if free := space - length:
            available[free].append(packed)
            remaining.add(free)
    return bins


def gather_bfd_packs(examples: pa.Table, seq_length: int, strategy: str) -> pa.Table | None:
    """Pack a plain integer token column. A layout outside this contract goes through the general packer."""
    if strategy not in ("bfd", "bfd_split") or examples.column_names != ["input_ids"] or seq_length <= 0:
        return None
    tokens = examples.column(0)
    if not pa.types.is_list(tokens.type) or not pa.types.is_integer(tokens.type.value_type):
        return None

    spans: list[_Span] = []
    source: list[np.ndarray] = []
    for chunk_id, chunk in enumerate(tokens.chunks):
        if not isinstance(chunk, pa.ListArray) or chunk.null_count or chunk.values.null_count:
            return None
        source.append(chunk.values.to_numpy())
        offsets = chunk.offsets.to_pylist()
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
            if strategy == "bfd":
                stop = min(stop, start + seq_length)
            spans.extend((chunk_id, pos, min(seq_length, stop - pos)) for pos in range(start, stop, seq_length))
    total = sum(span[2] for span in spans)
    if not 0 < total < 2**31:
        return None

    values = np.empty(total, dtype=source[0].dtype)
    pack_offsets = [0]
    piece_offsets = [0]
    lengths: list[int] = []
    dest = 0
    for packed in _best_fit_bins(spans, seq_length):
        for chunk_id, start, length in packed:
            values[dest : dest + length] = source[chunk_id][start : start + length]
            lengths.append(length)
            dest += length
        pack_offsets.append(dest)
        piece_offsets.append(len(lengths))

    ids = pa.ListArray.from_arrays(pack_offsets, pa.array(values, type=tokens.type.value_type))
    pieces = pa.ListArray.from_arrays(piece_offsets, pa.array(lengths, type=pa.int32()))
    return pa.Table.from_arrays([ids, pieces], names=["input_ids", "seq_lengths"])
