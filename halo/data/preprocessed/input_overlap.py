"""The sample's decode run in a forked child beside the tokenizer's parse, so the input load that follows finds its Arrow
stream cache written. A process of its own, because ``tokenizers`` holds the GIL for the whole parse.

The tool arguments declare the input when they are built, ``load_tokenizer`` starts the child, and every path out of
the tokenizer load and into the input load joins it.
"""

import contextlib
import os
from multiprocessing import get_context
from multiprocessing.process import BaseProcess

from halo.data.sources.parquet_stream_cache import load_parquet_file
from halo.data.sources.paths import data_file_builder, parse_dataset_source


def local_parquet_path(source: str) -> str | None:
    """The path of ``source`` when it is one local Parquet file: a decode that needs no network, credential or
    collective. An S3 URI is refused before it is parsed, so a malformed one still raises from the input load."""
    if source.startswith("s3://"):
        return None
    kind, _bucket, key = parse_dataset_source(source)
    return key if kind == "local" and data_file_builder(key) == "parquet" and os.path.isfile(key) else None


def _fill_cache(path: str) -> None:
    """The child's work: the load the input load makes, left in the cache and dropped. A failure stays here: the input
    load repeats the decode in its own process and raises its error."""
    with contextlib.suppress(Exception):
        load_parquet_file(path)
    os._exit(
        0
    )  # a plain return joins the build the parent forked beside this child, before load_input_dataset sees it


class InputOverlap:
    """The declared input and the child decoding it, one of each at most; used from the process's main thread."""

    def __init__(self):
        self._declared: str | None = None
        self._child: BaseProcess | None = None

    def declare(self, source: str) -> None:
        self._declared = source

    def start(self) -> None:
        """Forks the declared input's decode when it is one local Parquet file, and declares nothing afterwards. Call it
        before the surrounding load starts a thread: a fork taken beside one inherits its locks."""
        source, self._declared = self._declared, None
        self.join()
        path = None if source is None else local_parquet_path(source)
        if path is not None:
            with contextlib.suppress(Exception):  # a process that may not fork loads the input after the tokenizer
                child = get_context("fork").Process(target=_fill_cache, args=(path,))
                child.start()
                self._child = child

    def join(self) -> None:
        """Waits for the child, if any, and drops the declaration."""
        self._declared = None
        child, self._child = self._child, None
        if child is not None:
            child.join()


input_overlap = InputOverlap()
