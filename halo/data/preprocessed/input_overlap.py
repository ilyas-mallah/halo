"""The sample's decode run in a forked child beside the tokenizer's parse, so the input load that follows finds it done. A
process of its own, because ``tokenizers`` holds the GIL for the whole parse. The child decodes with the native page
decoder into an arena the two processes share and the input load adopts the table from it; a file the decoder does not
read is decoded the page group way into the Arrow stream cache, which the input load maps.

The tool arguments declare the input when they are built, ``load_tokenizer`` starts the child, and every path out of
the tokenizer load and into the input load joins it.
"""

import contextlib
import os
from multiprocessing import get_context
from multiprocessing.process import BaseProcess

from halo.data.sources import native_parquet
from halo.data.sources.parquet_stream_cache import identity_name, load_parquet_file
from halo.data.sources.paths import data_file_builder, parse_dataset_source


def local_parquet_path(source: str) -> str | None:
    """The path of ``source`` when it is one local Parquet file: a decode that needs no network, credential or
    collective. An S3 URI is refused before it is parsed, so a malformed one still raises from the input load."""
    if source.startswith("s3://"):
        return None
    kind, _bucket, key = parse_dataset_source(source)
    return key if kind == "local" and data_file_builder(key) == "parquet" and os.path.isfile(key) else None


def _fill(path: str, arena: native_parquet.SharedArena | None) -> None:
    """The child's work: the native decode into the shared arena, else the load the input load makes, left in the cache and
    dropped. A failure stays here: the input load repeats the decode in its own process and raises its error."""
    with contextlib.suppress(Exception):
        decoded = False
        if arena is not None:
            with contextlib.suppress(
                Exception
            ):  # a file or a host the native decoder does not read: the page group way
                native_parquet.decode_into(arena, path)
                decoded = True
        if not decoded:
            load_parquet_file(path)
    os._exit(
        0
    )  # a plain return joins the build the parent forked beside this child, before load_input_dataset sees it


class InputOverlap:
    """The declared input and the child decoding it, one of each at most; used from the process's main thread."""

    def __init__(self):
        self._declared: str | None = None
        self._child: BaseProcess | None = None
        self._arena: native_parquet.SharedArena | None = None
        self._path: str | None = None

    def declare(self, source: str) -> None:
        self._declared = source
        native_parquet.forget()

    def start(self) -> None:
        """Forks the declared input's decode when it is one local Parquet file, and declares nothing afterwards. Call it
        before the surrounding load starts a thread: a fork taken beside one inherits its locks."""
        source, self._declared = self._declared, None
        self.join()
        path = None if source is None else local_parquet_path(source)
        if path is not None:
            with contextlib.suppress(Exception):  # a process that may not fork loads the input after the tokenizer
                arena = None
                if native_parquet.enabled():
                    with contextlib.suppress(Exception):  # no room for an arena: the decode goes through the cache
                        arena = native_parquet.SharedArena(os.path.getsize(path))
                child = get_context("fork").Process(target=_fill, args=(path, arena))
                child.start()
                self._child, self._arena, self._path = child, arena, path

    def join(self) -> None:
        """Waits for the child, if any, adopts the table it decoded natively, and drops the declaration."""
        self._declared = None
        child, self._child = self._child, None
        arena, path, self._arena, self._path = self._arena, self._path, None, None
        if child is not None:
            child.join()
            if arena is not None and path is not None:
                with contextlib.suppress(
                    Exception
                ):  # no table adopted: the input load decodes as the serial load does
                    table = arena.table()
                    if table is not None:
                        native_parquet.adopt(identity_name(path), table)


input_overlap = InputOverlap()
