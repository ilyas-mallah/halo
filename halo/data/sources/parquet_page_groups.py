"""Decodes a local Parquet file with every core, even a file of a single row group: each column chunk's pages are cut
into groups, each group is framed as a Parquet file of its own (the chunk's dictionary page and the group's data pages,
copied unchanged, under a footer rewritten from the file's), and pyarrow decodes the groups on a thread pool. Arrow's
own reader decodes every page, so the values are the file's."""

import base64
import os
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.sources.thrift_compact import BINARY, I64, LIST, STRUCT, Field, decode_struct, encode_struct, find

_MAGIC = b"PAR1"
# Page types, and the footer, row group, chunk and page header fields this reads or rewrites (parquet.thrift ids).
_DATA_PAGE, _DICTIONARY_PAGE, _DATA_PAGE_V2 = 0, 2, 3
_FILE_SCHEMA, _FILE_ROWS, _FILE_ROW_GROUPS, _FILE_KEY_VALUES, _FILE_ORDERS, _FILE_ENCRYPTION = 2, 3, 4, 5, 7, 8
_SCHEMA_CHILDREN = 5
_GROUP_COLUMNS, _GROUP_BYTES, _GROUP_ROWS = 1, 2, 3
_CHUNK_PATH, _CHUNK_OFFSET, _CHUNK_META, _CHUNK_CRYPTO, _CHUNK_ENCRYPTED_META = 1, 2, 3, 8, 9
# ColumnMetaData: type, encodings, path, codec and key/value metadata are kept; the value count, sizes and offsets are
# the group's; statistics, page index and bloom filter offsets are dropped.
_META_KEPT = (1, 2, 3, 4, 8)
_META_VALUES, _META_UNCOMPRESSED, _META_COMPRESSED, _META_DATA_OFFSET, _META_DICTIONARY_OFFSET = 5, 6, 7, 9, 11
_PAGE_TYPE, _PAGE_UNCOMPRESSED, _PAGE_COMPRESSED, _PAGE_V1, _DICTIONARY_HEADER, _PAGE_V2 = 1, 2, 3, 5, 7, 8
_ARROW_SCHEMA = b"ARROW:schema"
_HEADER_READ = 1 << 10  # the first read of a page header; one carrying long statistics is read again, larger
_HEADER_MAX = 1 << 24
# Groups per thread, so a thread that finishes early takes another group instead of idling at the end.
_GROUPS_PER_THREAD = 4


class Uncovered(ValueError):
    """The file has a shape this does not frame; the caller reads it with pyarrow's own reader."""


@dataclass(frozen=True)
class _Page:
    start: int  # the header's offset in the file
    end: int  # where the body ends
    decoded: int  # header and decompressed body
    values: int
    body: int = 0  # where the body starts, after the header
    compressed: int = 0  # body bytes in the file
    uncompressed: int = 0  # body bytes once decompressed
    encoding: int = -1  # the page's value encoding
    levels: int = -1  # the encoding of its definition levels, for a data page v1
    v1: bool = False


@dataclass(frozen=True)
class _Group:
    row_group: int
    column: int
    rows: int
    dictionary: _Page | None
    pages: tuple[_Page, ...]


class PageGroupReader:
    """One open Parquet file, its footer checked to re-encode byte for byte and every page header walked. Raises
    :class:`Uncovered` for encryption, a nested, repeated or dictionary-typed column, an index page, or pages that do
    not add up to their footer."""

    def __init__(self, path: str):
        self.file = pq.ParquetFile(path)
        self.schema = self.file.schema_arrow
        self._fd = os.open(path, os.O_RDONLY)
        self._framing = threading.local()
        try:
            self._footer = self._read_footer()
            self._chunks = self._walk()
        except BaseException:
            os.close(self._fd)
            raise

    def __enter__(self) -> "PageGroupReader":
        return self

    def __exit__(self, *exc) -> None:
        os.close(self._fd)

    def row_group_bytes(self, index: int) -> int:
        """A row group's decoded size: every page header and decompressed body."""
        return sum(page.decoded for dictionary, pages in self._chunks[index] for page in (dictionary, *pages) if page)

    def read(self, row_groups: Sequence[int], threads: int) -> pa.Table:
        """The rows of ``row_groups`` as ``ParquetFile.read_row_groups`` gives them, decoded on ``threads`` threads."""
        groups = list(self._plan(row_groups, max(1, threads) * _GROUPS_PER_THREAD))
        with ThreadPoolExecutor(max(1, min(threads, len(groups)))) as pool:
            pieces = list(pool.map(self._decode, groups))
        columns: list[list[pa.Array]] = [[] for _ in self.schema]
        for group, piece in zip(groups, pieces, strict=True):  # row group major, then column, then page order
            columns[group.column].extend(piece.chunks)
        arrays = [pa.chunked_array(parts, field.type) for parts, field in zip(columns, self.schema, strict=True)]
        table = pa.Table.from_arrays(arrays, schema=self.schema)
        expected = sum(self.file.metadata.row_group(index).num_rows for index in row_groups)
        if table.num_rows != expected:
            raise Uncovered(f"the groups decode to {table.num_rows} rows where the footer holds {expected}")
        return table

    def native_plan(self) -> tuple[list[dict], list[tuple[int, int]]]:
        """The pages of every column chunk for the native decoder (native_parquet.py), row group major, then column, a
        dictionary page before its data pages, and for each data page the (row group, column) it fills. Raises
        :class:`Uncovered` for a column that is not a flat string or binary one, a codec other than Snappy or none, or a page
        that is not a data page v1."""
        descriptors = self.file.schema
        for column, field in enumerate(self.schema):
            if not (pa.types.is_string(field.type) or pa.types.is_binary(field.type)):
                raise Uncovered(f"column {field.name} is not a string or binary column")
            if (
                descriptors.column(column).physical_type != "BYTE_ARRAY"
                or descriptors.column(column).max_definition_level > 1
            ):
                raise Uncovered(f"column {field.name} is not a flat byte array column")
        pages: list[dict] = []
        owners: list[tuple[int, int]] = []
        for row_group, chunks in enumerate(self._chunks):
            for column, (dictionary, data_pages) in enumerate(chunks):
                codec = self.file.metadata.row_group(row_group).column(column).compression
                if codec not in ("SNAPPY", "UNCOMPRESSED"):
                    raise Uncovered(f"column {self.schema.field(column).name} is compressed with {codec}")
                max_def = descriptors.column(column).max_definition_level
                dictionary_at = -1
                for page in ((dictionary,) if dictionary else ()) + tuple(data_pages):
                    if not page.v1:
                        raise Uncovered("a data page v2")
                    is_dictionary = page is dictionary
                    if is_dictionary:
                        dictionary_at = len(pages)
                    pages.append(
                        {
                            "body": page.body,
                            "compressed": page.compressed,
                            "uncompressed": page.uncompressed,
                            "values": page.values,
                            "encoding": page.encoding,
                            "codec": 1 if codec == "SNAPPY" else 0,
                            "max_def": max_def,
                            "dictionary": int(is_dictionary),
                            "dict_page": -1 if is_dictionary else dictionary_at,
                            "levels": page.levels,
                        }
                    )
                    owners.append((row_group, column))
        return pages, owners

    def _read_footer(self) -> list[Field]:
        size = os.fstat(self._fd).st_size
        tail = os.pread(self._fd, 8, size - 8)
        if len(tail) != 8 or tail[4:] != _MAGIC:
            raise Uncovered("not a plaintext Parquet footer")
        length = int.from_bytes(tail[:4], "little")
        raw = os.pread(self._fd, length, size - 8 - length)
        try:
            footer, end = decode_struct(raw)
        except ValueError as error:
            raise Uncovered(f"the footer does not decode: {error}") from error
        if end != length or encode_struct(footer) != raw:
            raise Uncovered("the footer does not re-encode to its own bytes")
        if find(footer, _FILE_ENCRYPTION) is not None:
            raise Uncovered("the file is encrypted")
        if not self.file.metadata.num_rows:
            raise Uncovered("the file holds no row")
        descriptors = self.file.schema
        if len(descriptors) != len(self.schema) or any(
            descriptors.column(i).max_repetition_level or descriptors.column(i).path != field.name
            for i, field in enumerate(self.schema)
        ):
            raise Uncovered("a nested or repeated column")
        if any(pa.types.is_nested(field.type) or pa.types.is_dictionary(field.type) for field in self.schema):
            raise Uncovered("a nested or dictionary-typed column")
        return footer

    def _walk(self) -> list[list[tuple[_Page | None, list[_Page]]]]:
        """Per row group, per column: the dictionary page and the data pages, checked against the footer."""
        row_groups = find(self._footer, _FILE_ROW_GROUPS)
        walked = []
        for fields in row_groups.value[1] if row_groups else ():
            chunks = find(fields, _GROUP_COLUMNS).value[1]
            if len(chunks) != len(self.schema):
                raise Uncovered("a row group's column chunks do not match the schema")
            walked.append([self._pages(chunk, find(fields, _GROUP_ROWS).value) for chunk in chunks])
        return walked

    def _pages(self, chunk: list[Field], rows: int) -> tuple[_Page | None, list[_Page]]:
        if any(find(chunk, field) is not None for field in (_CHUNK_PATH, _CHUNK_CRYPTO, _CHUNK_ENCRYPTED_META)):
            raise Uncovered("a column chunk stored in another file, or encrypted")
        meta = find(chunk, _CHUNK_META).value
        start = find(meta, _META_DATA_OFFSET).value
        dictionary_offset = find(meta, _META_DICTIONARY_OFFSET)
        if dictionary_offset is not None and 0 < dictionary_offset.value < start:
            start = dictionary_offset.value
        end = start + find(meta, _META_COMPRESSED).value
        dictionary, pages, at = None, [], start
        while at < end:
            header, length = self._header(at, end)
            body_end = at + length + find(header, _PAGE_COMPRESSED).value
            kind = find(header, _PAGE_TYPE).value
            inner = find(header, _PAGE_V1 if kind == _DATA_PAGE else _PAGE_V2)
            values = find(inner.value, 1).value if inner is not None else 0
            if kind == _DICTIONARY_PAGE:
                dictionary_header = find(header, _DICTIONARY_HEADER)
                encoding = find(dictionary_header.value, 2) if dictionary_header is not None else None
                values = find(dictionary_header.value, 1).value if dictionary_header is not None else 0
            else:
                encoding = find(inner.value, 2) if inner is not None else None
            levels = find(inner.value, 3) if kind == _DATA_PAGE and inner is not None else None
            page = _Page(
                at,
                body_end,
                length + find(header, _PAGE_UNCOMPRESSED).value,
                values,
                body=at + length,
                compressed=find(header, _PAGE_COMPRESSED).value,
                uncompressed=find(header, _PAGE_UNCOMPRESSED).value,
                encoding=encoding.value if encoding is not None else -1,
                levels=levels.value if levels is not None else -1,
                v1=kind in (_DATA_PAGE, _DICTIONARY_PAGE),
            )
            if kind == _DICTIONARY_PAGE and dictionary is None and not pages:
                dictionary = page
            elif kind in (_DATA_PAGE, _DATA_PAGE_V2) and inner is not None:
                pages.append(page)
            else:
                raise Uncovered(f"a page of type {kind} where data pages follow at most one dictionary page")
            at = body_end
        counted = sum(page.values for page in pages)
        if at != end or not pages or counted != find(meta, _META_VALUES).value or counted != rows:
            raise Uncovered("the pages do not add up to the column chunk, one value per row, that the footer holds")
        return dictionary, pages

    def _header(self, at: int, end: int) -> tuple[list[Field], int]:
        """The page header at ``at`` and its length in bytes."""
        size = _HEADER_READ
        while True:
            raw = os.pread(self._fd, min(size, end - at), at)
            try:
                return decode_struct(raw)
            except ValueError as error:
                if len(raw) == end - at or size >= _HEADER_MAX:
                    raise Uncovered(f"a page header does not decode: {error}") from error
                size *= 4

    def _plan(self, row_groups: Sequence[int], target_groups: int) -> Iterator[_Group]:
        """Each column chunk's pages cut into consecutive groups of about the same decoded size."""
        target = sum(self.row_group_bytes(index) for index in row_groups) / target_groups
        for index in row_groups:
            for column, (dictionary, pages) in enumerate(self._chunks[index]):
                cut, size = 0, 0
                for at, page in enumerate(pages):
                    size += page.decoded
                    if size >= target or at == len(pages) - 1:
                        chosen = tuple(pages[cut : at + 1])
                        yield _Group(index, column, sum(page.values for page in chosen), dictionary, chosen)
                        cut, size = at + 1, 0

    def _decode(self, group: _Group) -> pa.ChunkedArray:
        """One group framed as its own file and decoded by pyarrow; its column must come back as the file's."""
        tail = self._group_footer(group)
        spans = [(group.dictionary.start, group.dictionary.end)] if group.dictionary else []
        spans.append((group.pages[0].start, group.pages[-1].end))
        framed = self._frame(len(_MAGIC) + sum(end - start for start, end in spans) + len(tail) + 8)
        framed[: len(_MAGIC)] = np.frombuffer(_MAGIC, np.uint8)
        at = len(_MAGIC)
        for start, end in spans:
            if os.preadv(self._fd, [memoryview(framed[at : at + end - start])], start) != end - start:
                raise Uncovered("the file got shorter while it was read")
            at += end - start
        framed[at:] = np.frombuffer(tail + len(tail).to_bytes(4, "little") + _MAGIC, np.uint8)
        table = pq.ParquetFile(pa.py_buffer(framed)).read(use_threads=False)
        field = self.schema.field(group.column)
        if table.num_rows != group.rows or not table.schema.field(0).equals(field, check_metadata=True):
            raise Uncovered(f"column {field.name} decodes as {table.schema.field(0)}, not as the file's {field}")
        column = table.column(0)
        if _frames(column, framed):
            raise Uncovered("a decoded column views the buffer it was framed in, which the next group reuses")
        return column

    def _frame(self, size: int) -> np.ndarray:
        """A writable ``size`` byte buffer this thread frames a group in, reused for the groups after it.

        A buffer of its own per group faults and zeroes as many fresh pages as the file holds compressed bytes, which
        on the sample at one thread is 1.6 s against 0.04 s to fill the same buffer again. Each thread holds the largest
        group it has framed, since the group sizes differ by little and the pool hands threads groups in turn."""
        held = getattr(self._framing, "buffer", None)
        if held is None or held.nbytes < size:
            held = self._framing.buffer = np.empty(size, np.uint8)
        return held[:size]

    def _group_footer(self, group: _Group) -> bytes:
        """The file's footer cut to ``group``: one row group of its one column at offsets inside the group's own file,
        its rows and values, and its column's Arrow field as the only ``ARROW:schema`` entry."""
        row_group = find(self._footer, _FILE_ROW_GROUPS).value[1][group.row_group]
        meta = find(find(row_group, _GROUP_COLUMNS).value[1][group.column], _CHUNK_META).value
        pages = ((group.dictionary,) if group.dictionary else ()) + group.pages
        decoded = sum(page.decoded for page in pages)
        data_offset = len(_MAGIC) + (group.dictionary.end - group.dictionary.start if group.dictionary else 0)
        group_meta = [field for field in meta if field.id in _META_KEPT] + [
            Field(_META_VALUES, I64, group.rows),
            Field(_META_UNCOMPRESSED, I64, decoded),
            Field(_META_COMPRESSED, I64, sum(page.end - page.start for page in pages)),
            Field(_META_DATA_OFFSET, I64, data_offset),
        ]
        if group.dictionary:
            group_meta.append(Field(_META_DICTIONARY_OFFSET, I64, len(_MAGIC)))
        chunk = [Field(_CHUNK_OFFSET, I64, len(_MAGIC)), Field(_CHUNK_META, STRUCT, sorted(group_meta, key=_id))]
        one_row_group = [
            Field(_GROUP_COLUMNS, LIST, (STRUCT, [chunk])),
            Field(_GROUP_BYTES, I64, decoded),
            Field(_GROUP_ROWS, I64, group.rows),
        ]
        root, *leaves = find(self._footer, _FILE_SCHEMA).value[1]
        root = [Field(field.id, field.kind, 1) if field.id == _SCHEMA_CHILDREN else field for field in root]
        arrow = base64.b64encode(pa.schema([self.schema.field(group.column)]).serialize().to_pybytes())
        key_values = (STRUCT, [[Field(1, BINARY, _ARROW_SCHEMA), Field(2, BINARY, arrow)]])
        replaced = {
            _FILE_SCHEMA: (STRUCT, [root, leaves[group.column]]),
            _FILE_ROWS: group.rows,
            _FILE_ROW_GROUPS: (STRUCT, [one_row_group]),
            _FILE_KEY_VALUES: key_values,
        }
        fields = [Field(field.id, field.kind, replaced.get(field.id, field.value)) for field in self._footer]
        orders = find(fields, _FILE_ORDERS)
        if orders is not None:
            orders.value = (orders.value[0], [orders.value[1][group.column]])
        if find(fields, _FILE_KEY_VALUES) is None:
            fields = sorted([*fields, Field(_FILE_KEY_VALUES, LIST, key_values)], key=_id)
        return encode_struct(fields)


def _id(field: Field) -> int:
    return field.id


def _frames(column: pa.ChunkedArray, framed: np.ndarray) -> bool:
    """Whether any buffer of ``column`` is a view of ``framed``, which the next group overwrites."""
    start = pa.py_buffer(framed).address
    end = start + framed.nbytes
    return any(
        buffer is not None and start <= buffer.address < end for chunk in column.chunks for buffer in chunk.buffers()
    )
