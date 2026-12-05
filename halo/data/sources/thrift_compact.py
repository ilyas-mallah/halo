"""The Thrift compact protocol Parquet writes its footer and page headers in: a struct decoded to its fields and
encoded back to the same bytes, so a footer can be rewritten field by field without a Thrift schema."""

from dataclasses import dataclass
from typing import Any

STOP, TRUE, FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = range(13)
_INTEGERS = (I16, I32, I64)


@dataclass
class Field:
    """One struct field: its id, its compact type and its value (a ``list[Field]`` for a struct, a ``(type, items)``
    pair for a list or set, a ``(key type, value type, pairs)`` triple for a map)."""

    id: int
    kind: int
    value: Any


def decode_struct(data: memoryview | bytes, at: int = 0) -> tuple[list[Field], int]:
    """The fields of the struct starting at ``at``, and the offset just past it. Malformed bytes raise ValueError."""
    try:
        return _struct(memoryview(data), at)
    except IndexError as error:
        raise ValueError(f"a Thrift struct at byte {at} runs past the end of its buffer") from error


def encode_struct(fields: list[Field]) -> bytes:
    """``fields`` in the compact protocol, field ids as deltas where they fit, as every Parquet writer emits them."""
    out = bytearray()
    _write_struct(out, fields)
    return bytes(out)


def find(fields: list[Field], field_id: int) -> Field | None:
    return next((field for field in fields if field.id == field_id), None)


def _varint(view: memoryview, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = view[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7
        if shift > 70:
            raise ValueError("a Thrift varint is longer than ten bytes")


def _zigzag(raw: int) -> int:
    return (raw >> 1) ^ -(raw & 1)


def _value(view: memoryview, at: int, kind: int) -> tuple[Any, int]:
    if kind in _INTEGERS:
        raw, at = _varint(view, at)
        return _zigzag(raw), at
    if kind == BYTE:
        return view[at], at + 1
    if kind in (TRUE, FALSE):  # a bool inside a list: one byte, 1 for true
        return view[at] == TRUE, at + 1
    if kind == DOUBLE:
        return bytes(view[at : at + 8]), at + 8
    if kind == BINARY:
        size, at = _varint(view, at)
        if at + size > len(view):
            raise ValueError("a Thrift binary runs past the end of its buffer")
        return bytes(view[at : at + size]), at + size
    if kind == STRUCT:
        return _struct(view, at)
    if kind in (LIST, SET):
        header = view[at]
        size, element = header >> 4, header & 0xF
        at += 1
        if size == 15:
            size, at = _varint(view, at)
        items = []
        for _ in range(size):
            item, at = _value(view, at, element)
            items.append(item)
        return (element, items), at
    if kind == MAP:
        size, at = _varint(view, at)
        if not size:
            return (0, 0, []), at
        key_kind, value_kind = view[at] >> 4, view[at] & 0xF
        at += 1
        pairs = []
        for _ in range(size):
            key, at = _value(view, at, key_kind)
            item, at = _value(view, at, value_kind)
            pairs.append((key, item))
        return (key_kind, value_kind, pairs), at
    raise ValueError(f"unknown Thrift compact type {kind}")


def _struct(view: memoryview, at: int) -> tuple[list[Field], int]:
    fields, last = [], 0
    while True:
        byte = view[at]
        at += 1
        if byte == STOP:
            return fields, at
        kind, delta = byte & 0xF, byte >> 4
        if delta:
            field_id = last + delta
        else:
            raw, at = _varint(view, at)
            field_id = _zigzag(raw)
        if kind in (TRUE, FALSE):
            value = kind == TRUE
        else:
            value, at = _value(view, at, kind)
        fields.append(Field(field_id, kind, value))
        last = field_id


def _write_varint(out: bytearray, value: int) -> None:
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)


def _write_value(out: bytearray, kind: int, value: Any) -> None:
    if kind in _INTEGERS:
        _write_varint(out, (value << 1) ^ (value >> 63))
    elif kind == BYTE:
        out.append(value)
    elif kind in (TRUE, FALSE):
        out.append(TRUE if value else FALSE)
    elif kind == DOUBLE:
        out += value
    elif kind == BINARY:
        _write_varint(out, len(value))
        out += value
    elif kind == STRUCT:
        _write_struct(out, value)
    elif kind in (LIST, SET):
        element, items = value
        if len(items) < 15:
            out.append(len(items) << 4 | element)
        else:
            out.append(0xF0 | element)
            _write_varint(out, len(items))
        for item in items:
            _write_value(out, element, item)
    elif kind == MAP:
        key_kind, value_kind, pairs = value
        _write_varint(out, len(pairs))
        if pairs:
            out.append(key_kind << 4 | value_kind)
        for key, item in pairs:
            _write_value(out, key_kind, key)
            _write_value(out, value_kind, item)
    else:
        raise ValueError(f"unknown Thrift compact type {kind}")


def _write_struct(out: bytearray, fields: list[Field]) -> None:
    last = 0
    for field in fields:
        kind = (TRUE if field.value else FALSE) if field.kind in (TRUE, FALSE) else field.kind
        if 0 < field.id - last <= 15:
            out.append((field.id - last) << 4 | kind)
        else:
            out.append(kind)
            _write_varint(out, (field.id << 1) ^ (field.id >> 15))
        if kind not in (TRUE, FALSE):
            _write_value(out, kind, field.value)
        last = field.id
    out.append(STOP)
