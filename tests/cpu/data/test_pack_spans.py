import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import _TRL_PACKERS, _pack_batches
from halo.data.pipeline.pack_spans import gather_bfd_packs


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("value_type", [pa.int32(), pa.int64()])
def test_pack_spans_preserves_ties_and_chunk_offsets(strategy, value_type):
    rows = [[0], [1, 2, 3], [], [4, 5, 6], [7, 8], [9], list(range(10, 26)), [26, 27], [28]]
    tokens = pa.array(rows, type=pa.list_(value_type))
    examples = pa.table({"input_ids": pa.chunked_array([tokens.slice(1, 4), tokens.slice(5, 3)])})
    reference = _TRL_PACKERS[strategy](examples, 5)

    packed = gather_bfd_packs(examples, 5, strategy)
    if strategy == "wrapped":
        assert packed is None
    else:
        assert packed is not None and packed.equals(reference)

    indexed = Dataset(examples).select([6, 5, 3, 0, 3, 4, 1, 2]).with_format("arrow")
    starts = pa.table({"batch_start": [0]})
    assert _pack_batches(starts, indexed, 5, strategy).equals(_TRL_PACKERS[strategy](indexed[:], 5))


def test_aligned_labels_use_the_general_packer():
    dataset = Dataset.from_dict({"input_ids": [[1, 2], [3, 4, 5, 6, 7, 8]], "labels": [[-100, 2], [3, 4, 5, 6, 7, 8]]})
    rows = dataset.with_format("arrow")
    assert gather_bfd_packs(rows[:], 5, "bfd") is None
    assert _pack_batches(pa.table({"batch_start": [0]}), rows, 5, "bfd").equals(_TRL_PACKERS["bfd"](rows[:], 5))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
