"""Rank-coordinated dataset map, filter, whole-dataset transform and pack: the load rank runs each operation to a
deterministic cache file and the others load it back. Set ``HF_DATASETS_CACHE`` to a directory all ranks share."""

import contextlib
import functools
import inspect
import logging
import os
import shutil
import types
import uuid
from collections.abc import Callable, Sequence
from typing import Any

import datasets
import multiprocess
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict, Features, load_from_disk
from datasets import fingerprint as hf_fingerprint
from multiprocess.reduction import ForkingPickler
from trl.data_utils import _pack_bfd, _pack_wrapped

from halo.data.pipeline.map_cache_key import (
    map_cache_file_name,
    packed_cache_file_name,
    stamp_cache_key,
    transform_cache_name,
)
from halo.data.pipeline.map_column_types import (
    build_pinned_map_fn,
    build_typed_map_fn,
    has_json_columns,
    has_json_leaves,
    merge_retyped_columns,
)
from halo.data.pipeline.native_pack import pack_dataset
from halo.data.pipeline.rejected_rows import dataset_total_size, is_valid_example, report_rejected_rows
from halo.data.sources.dataset_cache import publish_cached_download
from halo.env import env_int
from halo.hardware import available_cpu_count
from halo.log import warn_once
from halo.runtime.collectives import broadcast_from_rank0
from halo.runtime.consensus import store_join_recorded_failure
from halo.runtime.filesystem import fs_aware_makedirs, is_fs_load_rank
from halo.runtime.ranks import (
    get_global_rank,
    get_local_world_size,
    is_local_main_process,
    launcher_global_world_size,
)

logger = logging.getLogger(__name__)

# Where :func:`scratch_dataset_maps` redirects coordinated operations, for its block.
_scratch_cache_dir: str | None = None

# The rows TRL's ``pack_dataset`` packs as one unit: its batched map leaves ``batch_size`` at the datasets default.
_PACK_BATCH_ROWS = inspect.signature(Dataset.map).parameters["batch_size"].default


def _pack_wrapped_with_document_lengths(examples: pa.Table, seq_length: int) -> pa.Table:
    """TRL's wrapped pack plus the ``seq_lengths`` its chunks lack: each row's pieces of the source documents, cut at
    document ends and at the chunk edge, summing to the row length."""
    packed = _pack_wrapped(examples, seq_length)
    document_ends = np.cumsum(pc.list_value_length(examples["input_ids"]).to_numpy(zero_copy_only=False))
    total = int(document_ends[-1]) if len(document_ends) else 0
    chunk_starts = np.arange(0, total, seq_length)
    # Unique drops the empty documents' repeated ends.
    cuts = np.unique(np.concatenate(([0], document_ends, chunk_starts, [total])))
    pieces = np.diff(cuts).astype(np.int32)
    row_of_piece = cuts[:-1] // seq_length
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row_of_piece, minlength=len(chunk_starts))))).astype(np.int32)
    lengths = pa.ListArray.from_arrays(offsets, pa.array(pieces, type=pa.int32()))
    return packed.append_column("seq_lengths", lengths)


_TRL_PACKERS = {
    "bfd": functools.partial(_pack_bfd, on_seq_length_overflow="truncate"),
    "bfd_split": functools.partial(_pack_bfd, on_seq_length_overflow="split"),
    "wrapped": _pack_wrapped_with_document_lengths,
}


def dataset_num_proc_override() -> int | None:
    """``None`` while unset; below 1 raises."""
    name = "HALO_DATASET_NUM_PROC"
    override = env_int(name, None)
    if override is not None and override < 1:
        raise ValueError(
            f"{name}={override} is invalid: the num_proc override must be >= 1 "
            f"(use 1 to disable dataset-map multiprocessing)."
        )
    return override


def _resolve_dataset_num_proc() -> int:
    """Three quarters of the CPUs this process may use, at most 64. The load rank runs a coordinated operation while
    its node's other ranks wait and read its cache files back; those ranks compute only on a per-rank key (a
    pre-sharded load), sharing the count then."""
    override = dataset_num_proc_override()
    if override is not None:
        return override
    # max(1, ...): datasets reads 0 as "no multiprocessing" on some paths and rejects it on others.
    return max(1, min(available_cpu_count() * 3 // 4, 64))


DATASET_NUM_PROC = _resolve_dataset_num_proc()


def resolve_map_num_proc(configured: int | None) -> int:
    """Unset means the toolkit default, not 1 worker."""
    return configured or DATASET_NUM_PROC


def _maps_in_workers(num_proc: int | None) -> bool:
    """At 1 or below ``datasets`` gets ``None`` and maps in process."""
    return num_proc is not None and num_proc > 1


def datasets_cache_dir() -> str:
    return os.environ.get("HF_DATASETS_CACHE") or str(datasets.config.HF_DATASETS_CACHE)


def ensure_cache_dir() -> str:
    """COLLECTIVE: :func:`datasets_cache_dir` (inside :func:`scratch_dataset_maps`, its staging dir), so a read-only or
    full volume raises on every rank."""
    cache_dir = _scratch_cache_dir or datasets_cache_dir()
    fs_aware_makedirs(cache_dir, writer_rank=is_local_main_process)
    return cache_dir


def reject_self_capturing_fn(func: Callable, num_proc: int | None, operation: str) -> None:
    """Refuse a bound method as a multi-worker map callable: at ``num_proc > 1`` dill pickles its whole ``self``
    graph to every worker, the model and under EP the unpicklable process groups included."""
    if not _maps_in_workers(num_proc):
        return
    target = func.func if isinstance(func, functools.partial) else func
    if inspect.ismethod(target):
        owner = type(getattr(target, "__self__", None)).__name__
        raise TypeError(
            f"{operation} got the bound method {owner}.{target.__name__} with num_proc={num_proc}. "
            f"Every worker would pickle its `self` — including the model and, under EP, the DeepEP/"
            f"NCCL process groups. Use a module-level function and pass its state via fn_kwargs."
        )


# Callables of running multi-worker operations by cache key. A forked worker inherits its own copy-on-write view of the
# callable, so the tokenizer or processor it holds is neither pickled nor rebuilt per task.
_inherited_callables: dict[str, Callable] = {}


def _fetch_inherited_callable(cache_key: str) -> Callable:
    """The callable a forked worker inherited. A worker that is not a fork of the process which registered it holds
    none, and says so: bare, a miss would reach the parent as an operation whose subprocess died."""
    try:
        return _inherited_callables[cache_key]
    except KeyError:
        raise RuntimeError(
            f"The map worker for {cache_key} found no inherited callable: it is not a forked worker of the process "
            f"that ran the operation. Run under a fork start method, or map in one process with HALO_DATASET_NUM_PROC=1."
        ) from None


def _pool_children_forked() -> bool | None:
    """Whether the pool's live children were forked from this process: a child's class is its start method. ``None``
    while no child is up, which leaves the start method's own answer standing."""
    classes = {type(child) for child in multiprocess.active_children()}  # type: ignore[attr-defined]
    if not classes:
        return None
    return all(issubclass(kind, multiprocess.context.ForkProcess) for kind in classes)


def _load_map_callable(payload: bytes, cache_key: str) -> Callable:
    """The bare callable a :class:`_WorkerCallable` pickled; ``cache_key`` only enters the fingerprint."""
    return ForkingPickler.loads(payload)


class _WorkerCallable:
    """A multi-worker map callable that reaches its workers without the per-task pickle ``datasets`` takes, about a
    second each for a captured tokenizer: inside its ``with`` block forked workers inherit it, any other pool gets one.
    ``cache_key`` rides along so the fingerprint ``datasets`` takes changes with the cache name."""

    def __init__(self, fn: Callable, fn_kwargs: dict | None, cache_key: str):
        self._fn = functools.partial(fn, **fn_kwargs) if fn_kwargs else fn
        self._cache_key = cache_key
        self._payload: bytes | None = None
        try:
            self._inherited = os.name == "posix" and multiprocess.get_start_method() == "fork"  # type: ignore[attr-defined]
        except (RuntimeError, ValueError):  # a context that names no start method yet
            self._inherited = False
        self._children_forked: bool | None = None

    def _inherits(self) -> bool:
        """Whether this task's worker can fetch the callable instead of unpickling it: the start method said fork and
        the pool's live children were in fact forked."""
        if not self._inherited:
            return False
        if self._children_forked is None:
            self._children_forked = _pool_children_forked()
        return self._children_forked is not False

    def __enter__(self) -> "_WorkerCallable":
        if self._inherited:
            _inherited_callables[self._cache_key] = self._fn
        return self

    def __exit__(self, *exc_info) -> None:
        _inherited_callables.pop(self._cache_key, None)

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    @property
    def inherited(self) -> bool:
        """Whether the start method is fork, so that forked workers inherit the callable inside the ``with`` block."""
        return self._inherited

    def pickled(self) -> bytes:
        """The one pickle every worker of a pool that is not forked shares, taken once."""
        if self._payload is None:
            # The pickler the pool's task queue uses, so a worker rebuilds what a per-task pickle would carry.
            self._payload = bytes(ForkingPickler.dumps(self._fn))
        return self._payload

    def __reduce__(self):
        if self._inherits():
            return _fetch_inherited_callable, (self._cache_key,)
        return _load_map_callable, (self.pickled(), self._cache_key)


def _remove_columns_by_split(
    dataset: DatasetDict, remove_columns: str | list[str] | None
) -> dict[str, list[str]] | None:
    """Each split's own list where a split lacks a column another split holds, a source's schemas not matching; None
    where the one list fits every split. A column no split holds stays listed, for ``datasets`` to refuse the typo."""
    if not remove_columns:
        return None
    listed = [remove_columns] if isinstance(remove_columns, str) else remove_columns
    held = set().union(*(split.column_names for split in dataset.values()))
    by_split = {
        name: [column for column in listed if column in split.column_names or column not in held]
        for name, split in dataset.items()
    }
    return None if all(len(columns) == len(listed) for columns in by_split.values()) else by_split


def _split_map_work(
    dataset: DatasetDict,
    fns: dict[str, Callable],
    remove_columns: dict[str, str | list[str] | None],
    desc: str | None,
    op_kwargs: dict,
) -> Callable[..., DatasetDict]:
    """``DatasetDict.map`` per split, each with its own function and columns to remove, as
    :func:`coordinated_dataset_operation` work. Not ``Dataset.map``, whose ``on_mixed_types`` default turns a mixed-type
    column into JSON where ``DatasetDict.map`` raises."""
    map_kwargs = {key: value for key, value in op_kwargs.items() if key != "remove_columns"}
    return lambda cache_file_names, **kwargs: DatasetDict(
        {
            name: DatasetDict({name: split}).map(
                fns[name],
                remove_columns=remove_columns[name],
                cache_file_names={name: cache_file_names[name]},
                desc=desc,
                **map_kwargs,
                **kwargs,
            )[name]
            for name, split in dataset.items()
        }
    )


def _operation_work(
    operation: str, dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict
) -> Callable[..., Dataset | DatasetDict]:
    """``datasets``' own map or filter of ``fn`` as :func:`coordinated_dataset_operation` work. A ``DatasetDict`` whose
    splits differ in the columns ``remove_columns`` lists maps per split."""
    if operation == "map" and isinstance(dataset, DatasetDict):
        by_split = _remove_columns_by_split(dataset, op_kwargs.get("remove_columns"))
        if by_split is not None:
            return _split_map_work(dataset, dict.fromkeys(dataset, fn), by_split, desc, op_kwargs)
    run_operation = getattr(dataset, operation)
    return lambda **kwargs: run_operation(fn, desc=desc, **op_kwargs, **kwargs)


def _typed_map_work(
    dataset: Dataset | DatasetDict, fn: Callable, desc: str | None, op_kwargs: dict, operation_name: str
) -> Callable[..., Dataset | DatasetDict]:
    """The map as :func:`coordinated_dataset_operation` work over a dataset with a ``Json``-bearing column: each split
    maps ``fn`` typed by its own such columns (:func:`build_typed_map_fn`), then :func:`merge_retyped_columns`."""
    remove_columns = op_kwargs.get("remove_columns")
    typed = functools.partial(
        build_typed_map_fn,
        fn,
        batched=op_kwargs.get("batched", False),
        writer_batch_size=op_kwargs.get("writer_batch_size"),
        operation=operation_name,
    )
    if isinstance(dataset, Dataset):
        run = _operation_work("map", dataset, typed(dataset.features, remove_columns), desc, op_kwargs)
    else:
        by_split = _remove_columns_by_split(dataset, remove_columns) or dict.fromkeys(dataset, remove_columns)
        fns = {name: typed(split.features, by_split[name]) for name, split in dataset.items()}
        run = _split_map_work(dataset, fns, by_split, desc, op_kwargs)
    return lambda **kwargs: merge_retyped_columns(run(**kwargs), operation_name)


def _map_or_filter_work(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    op_kwargs: dict,
    *,
    json_typed: bool,
    pinned: Features | None,
    operation_name: str,
) -> Callable[..., Dataset | DatasetDict]:
    """The work of a map or filter of ``fn``, as :func:`coordinated_dataset_operation` runs it. ``pinned`` is the
    ``features`` of a map that types a ``Json`` leaf. A map in workers is handed its :class:`_WorkerCallable` (entered by
    the caller, which owns ``fn_kwargs``) and a coroutine function stays bare: datasets' map and filter pick their async
    path off the callable they are handed."""
    if json_typed:
        return _typed_map_work(dataset, fn, desc, op_kwargs, operation_name)
    if pinned is not None:
        fn = build_pinned_map_fn(fn, pinned, batched=op_kwargs.get("batched", False))
    return _operation_work(operation, dataset, fn, desc, op_kwargs)


def _cached_map_or_filter(
    operation: str,
    dataset: Dataset | DatasetDict,
    fn: Callable,
    desc: str | None,
    num_proc: int,
    op_kwargs: dict,
    cache_key_extras: dict | None = None,
) -> Dataset | DatasetDict:
    """Shared body of the map and filter seams, so they cannot drift on which kwargs they refuse, which callables they
    reject or what enters the cache name."""
    operation_name = f"{operation} operation ({desc})" if desc else f"{operation} operation"
    # Execution knobs coordinated_dataset_operation sets itself: the on-disk cache is the cross-rank transport.
    owned = sorted(set(op_kwargs) & {"keep_in_memory", "load_from_cache_file"})
    if owned:
        raise TypeError(
            f"{operation_name} does not accept {owned}: coordinated dataset operations own these "
            f"execution knobs, so the value would be ignored. Drop them; the worker count is the "
            f"op's own num_proc parameter."
        )
    reject_self_capturing_fn(fn, num_proc, operation_name)
    # A map given ``features`` types every column by them.
    pinned = op_kwargs.get("features") if operation == "map" else None
    json_typed = operation == "map" and pinned is None and has_json_columns(dataset)
    json_pinned = pinned is not None and has_json_leaves(pinned)
    cache_file_name = map_cache_file_name(
        operation,
        fn,
        dataset,
        desc,
        op_kwargs,
        cache_key_extras=cache_key_extras,
        json_typed=json_typed or json_pinned,
    )
    # Wrapped after the naming, which reads the bare callable's source and closure. A coroutine function stays bare:
    # datasets' map and filter pick their async path off the callable they are handed.
    if _maps_in_workers(num_proc) and not inspect.iscoroutinefunction(fn):
        worker_fn = _WorkerCallable(fn, op_kwargs.pop("fn_kwargs", None), cache_file_name)
    else:
        worker_fn = contextlib.nullcontext(fn)

    with worker_fn as fn:
        work = _map_or_filter_work(
            operation,
            dataset,
            fn,
            desc,
            op_kwargs,
            json_typed=json_typed,
            pinned=pinned if json_pinned else None,
            operation_name=operation_name,
        )
        return coordinated_dataset_operation(
            work,
            dataset=dataset,
            operation_name=operation_name,
            num_proc=num_proc,
            cache_file_name=cache_file_name,
        )


def coordinated_map(
    dataset: Dataset | DatasetDict,
    map_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.map``; ``cache_key_extras`` keys the output-affecting tunables
    the function's source and closure do not show."""
    return _cached_map_or_filter("map", dataset, map_fn, desc, num_proc, map_kwargs, cache_key_extras)


_staged_pickle_fallbacks: set[str] = set()


def staged_map(
    dataset: Dataset, map_fn: Callable, desc: str | None = None, num_proc: int | None = None, **map_kwargs
) -> Dataset:
    """NOT collective: ``dataset.map`` for a transform that :func:`coordinated_dataset_transform` runs on the load rank
    alone, where a coordinated call would hold the peers outside its join. It keeps what :func:`coordinated_map` does
    to a map besides its cache: the callable inherited by forked workers or else pickled once for all of them, and the
    typed map of a dataset with a ``Json`` column. Where the workers are not forked, a callable their pickler refuses
    takes ``datasets``' own map, with one warning."""
    operation_name = f"staged map operation ({desc})" if desc else "staged map operation"
    reject_self_capturing_fn(map_fn, num_proc, operation_name)
    pinned = map_kwargs.get("features")
    json_typed = pinned is None and has_json_columns(dataset)
    pinned = pinned if pinned is not None and has_json_leaves(pinned) else None
    if not _maps_in_workers(num_proc) or inspect.iscoroutinefunction(map_fn):
        work = _map_or_filter_work(
            "map",
            dataset,
            map_fn,
            desc,
            map_kwargs,
            json_typed=json_typed,
            pinned=pinned,
            operation_name=operation_name,
        )
        return work(num_proc=None)
    worker_fn = _WorkerCallable(map_fn, map_kwargs.get("fn_kwargs"), operation_name)
    if not worker_fn.inherited:
        try:
            # The one pickle every worker shares, taken here so a callable that cannot take it is found before the map.
            worker_fn.pickled()
        except Exception as error:
            warn_once(
                logger,
                _staged_pickle_fallbacks,
                operation_name,
                "%s: the callable does not pickle for the workers once (%s: %s); mapping it as datasets does.",
                operation_name,
                type(error).__name__,
                str(error)[:300],
            )
            return dataset.map(map_fn, desc=desc, num_proc=num_proc, **map_kwargs)
    map_kwargs.pop("fn_kwargs", None)
    with worker_fn as fn:
        work = _map_or_filter_work(
            "map", dataset, fn, desc, map_kwargs, json_typed=json_typed, pinned=pinned, operation_name=operation_name
        )
        return work(num_proc=num_proc)


def coordinated_filter(
    dataset: Dataset | DatasetDict,
    filter_fn: Callable,
    desc: str | None = None,
    num_proc: int = DATASET_NUM_PROC,
    **filter_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: a deterministically-cached ``dataset.filter``."""
    return _cached_map_or_filter("filter", dataset, filter_fn, desc, num_proc, filter_kwargs)


def _run_or_record(work: Callable[[], Any], label: str) -> tuple[Any, BaseException | None]:
    """``(result, failure)``, any ``BaseException`` recorded: a rank-local raise would strand the peers in the join
    that follows, which raises it on every rank."""
    logger.info(f"{label}...")
    try:
        result = work()
    except BaseException as e:
        return None, e
    logger.info(f"{label} completed")
    return result, None


def _reject_operation_failure(failure: BaseException | None, operation_name: str) -> None:
    """COLLECTIVE (store join): the failing rank re-raises its own exception, whose type callers rely on, the peers a
    ``RuntimeError`` with the cause. The store carries the join, since peers wait out the writer's whole map."""
    store_join_recorded_failure("dataset_op", failure, f"Dataset operation {operation_name!r}")


def run_load_rank_first(work: Callable[[], Any], operation_name: str) -> Any:
    """COLLECTIVE (two store joins): run ``work`` on the load rank first, then every other rank, for work whose first
    run fills a cache. A failure in either phase raises on every rank. Never call it inside a main-first block, which
    would hold the peers outside both joins."""
    global_rank = get_global_rank()
    is_main = is_fs_load_rank()
    result, failure = None, None
    if is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Main (rank {global_rank})")
    _reject_operation_failure(failure, operation_name)
    if not is_main:
        result, failure = _run_or_record(work, f"[{operation_name}] Rank {global_rank} from the main rank's output")
    _reject_operation_failure(failure, operation_name)
    return result


def coordinated_dataset_operation(
    operation_fn: Callable,
    dataset: Dataset | DatasetDict,
    operation_name: str,
    num_proc: int | None,
    cache_file_name: str,
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a dataset op under :func:`run_load_rank_first` into ``cache_file_name``, which other ranks load.
    In a main-first block ``ensure_cache_dir``'s barrier would run on the main rank alone, skewing the store joins."""
    cache_dir = ensure_cache_dir()

    # A follower computes only on a per-rank key, when all the node's followers map at once, so each takes its share.
    if _maps_in_workers(num_proc) and not is_fs_load_rank():
        num_proc = max(1, num_proc // get_local_world_size())
    # None, not 1: HF still spawns a subprocess at num_proc=1.
    effective_num_proc = num_proc if _maps_in_workers(num_proc) else None
    operation_kwargs = {"num_proc": effective_num_proc, "load_from_cache_file": True}

    if isinstance(dataset, DatasetDict):
        split_cache_names = {split: cache_file_name.replace(".arrow", f"_{split}.arrow") for split in dataset}
        operation_kwargs["cache_file_names"] = {
            split: os.path.join(cache_dir, name) for split, name in split_cache_names.items()
        }
    else:
        operation_kwargs["cache_file_name"] = os.path.join(cache_dir, cache_file_name)

    # Idle Arrow arena pages the load left would make the map pool's fork copy memory it never touches.
    pa.default_memory_pool().release_unused()
    result = run_load_rank_first(functools.partial(operation_fn, **operation_kwargs), operation_name)

    # HF's _fingerprint/cache_files diverge between writer and loader ranks, so stamp a rank-stable key.
    if isinstance(dataset, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, split_cache_names[split])
    else:
        stamp_cache_key(result, cache_file_name)

    return result


@contextlib.contextmanager
def scratch_dataset_maps(staging_dir: str):
    """Every map inside the block writes under ``staging_dir``, removed on exit, including maps that would otherwise
    sit in the process-lifetime ``$TMPDIR/hf_datasets-*`` (``datasets`` has no setting, so its module-level holder is
    swapped). For work no later run re-reads, done by one process: other ranks would key elsewhere."""
    global _scratch_cache_dir
    caching = datasets.is_caching_enabled()
    held_temp_dir, held_cache_dir = hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES, _scratch_cache_dir
    os.makedirs(staging_dir)
    hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = types.SimpleNamespace(name=staging_dir)
    _scratch_cache_dir = staging_dir
    datasets.disable_caching()
    try:
        yield
    finally:
        if caching:
            datasets.enable_caching()
        hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES = held_temp_dir
        _scratch_cache_dir = held_cache_dir
        try:
            shutil.rmtree(staging_dir)
        except OSError as exc:  # never in place of the block's own error
            logger.warning(f"Could not remove the dataset-preparation staging directory {staging_dir}: {exc}")


def coordinated_dataset_transform(
    dataset: Dataset | DatasetDict,
    transform: Callable[[], Dataset | DatasetDict],
    operation_name: str,
    cache_key_extras: dict,
    functions: Sequence[Callable] = (),
) -> Dataset | DatasetDict:
    """COLLECTIVE: run a transform that cannot take a cache file (TRL's ``_prepare_dataset``, whose maps key random
    fingerprints; a row pipeline's whole prep) once per filesystem scope, publishing it for other ranks and later
    runs, which then read the prepared copy back instead of remapping. ``transform`` runs on the load rank alone, so
    it issues no collective: map plainly inside it, which stages into the publication's own scratch directory.
    ``functions`` are the callables the transform's rows pass through: their source is in the copy's name."""
    run_token = broadcast_from_rank0(uuid.uuid4().hex)
    target = os.path.join(
        ensure_cache_dir(), transform_cache_name(operation_name, dataset, cache_key_extras, run_token, functions)
    )

    def prepare_into(tmp_path: str) -> None:
        # Named like the publish's own temp dirs, so its stale-publish reaper collects one a crash left.
        with scratch_dataset_maps(f"{target}.tmp-{uuid.uuid4().hex}"):
            transform().save_to_disk(tmp_path)

    def publish_and_load() -> Dataset | DatasetDict:
        publish_cached_download(
            target,
            f"{target}.lock",
            operation_name,
            prepare_into,
            live_fingerprint=None,
            fresh_fingerprint=lambda: None,
        )
        return load_from_disk(target)

    result = run_load_rank_first(publish_and_load, operation_name)
    if isinstance(result, DatasetDict):
        for split, split_ds in result.items():
            stamp_cache_key(split_ds, f"{os.path.basename(target)}|{split}")
    else:
        stamp_cache_key(result, os.path.basename(target))
    return result


def coordinated_map_and_filter(
    dataset: Dataset | DatasetDict,
    process_fn: Callable,
    filter_field: str = "input_ids",
    num_proc: int = DATASET_NUM_PROC,
    remove_columns: list[str] | None = None,
    desc: str | None = None,
    cache_key_extras: dict | None = None,
    **map_kwargs,
) -> Dataset | DatasetDict:
    """COLLECTIVE: :func:`coordinated_map`, given ``map_kwargs`` too, then a filter dropping the rejection rows."""
    original_size = dataset_total_size(dataset)

    processed = coordinated_map(
        dataset,
        process_fn,
        desc=desc,
        num_proc=num_proc,
        remove_columns=remove_columns,
        cache_key_extras=cache_key_extras,
        **map_kwargs,
    )

    filtered = coordinated_filter(
        processed,
        functools.partial(is_valid_example, filter_field=filter_field),
        desc=f"filtering rejected {filter_field}",
        num_proc=num_proc,
    )

    report_rejected_rows(original_size, dataset_total_size(filtered), f"processing (checked via {filter_field})")
    return filtered


def _pack_batches(batch_starts: pa.Table, rows: Dataset, seq_length: int, strategy: str) -> pa.Table:
    """Packed rows of each ``_PACK_BATCH_ROWS``-row batch from a ``batch_start``, packed alone as in TRL's map."""
    packer = _TRL_PACKERS[strategy]
    starts = batch_starts.column("batch_start").to_pylist()
    return pa.concat_tables([packer(rows[start : start + _PACK_BATCH_ROWS], seq_length) for start in starts])


def coordinated_pack(
    dataset: Dataset,
    seq_length: int,
    strategy: str = "bfd",
    split: str = "train",
    num_proc: int = DATASET_NUM_PROC,
) -> Dataset:
    """COLLECTIVE: TRL's ``pack_dataset`` into a deterministic cache file the other ranks reuse. Workers pack whole
    batches, so rows match TRL's single-process pack at any worker count. The packed rows carry no ``attention_mask``:
    the packing collator builds its own and drops it."""
    if strategy not in _TRL_PACKERS:
        raise ValueError(f"Invalid packing strategy {strategy!r}: TRL packs with one of {sorted(_TRL_PACKERS)}.")
    operation_name = f"packing the {split} split"
    documents = dataset.remove_columns("attention_mask") if "attention_mask" in dataset.column_names else dataset
    # Wrapped rows once packed without ``seq_lengths``: a distinct name never serves those.
    cache_strategy = "wrapped_documents" if strategy == "wrapped" else strategy
    cache_file_name = packed_cache_file_name(documents, cache_strategy, seq_length, split)
    # One process packs its rows in memory: no ranks to hand a cache file to, and no pool to fork.
    in_process = (
        pack_dataset(documents, seq_length, strategy, _PACK_BATCH_ROWS, num_proc)
        if launcher_global_world_size() == 1
        else None
    )
    if in_process is not None:
        stamp_cache_key(in_process, cache_file_name)
        return _restore_source_format(in_process, documents)
    # Workers split the map's input contiguously at any boundary, so its rows are the batches, never the documents.
    batch_starts = Dataset.from_dict({"batch_start": list(range(0, len(dataset), _PACK_BATCH_ROWS))})
    num_proc = max(1, min(num_proc, len(batch_starts)))  # no idle worker, and no datasets warning about one
    pack = functools.partial(
        _pack_batches, rows=documents.with_format("arrow"), seq_length=seq_length, strategy=strategy
    )
    worker_pack = (
        _WorkerCallable(pack, None, cache_file_name) if _maps_in_workers(num_proc) else contextlib.nullcontext(pack)
    )

    def pack_rows(**operation_kwargs) -> Dataset:
        if not len(dataset):  # inside the work, so a rank's empty shard raises on every rank
            raise ValueError(f"Cannot pack the {split} split: it has no rows.")
        return batch_starts.with_format("arrow").map(
            worker_pack_fn,
            batched=True,
            batch_size=1,
            remove_columns=["batch_start"],
            desc=operation_name,
            **operation_kwargs,
        )

    with worker_pack as worker_pack_fn:
        packed = coordinated_dataset_operation(
            pack_rows,
            dataset=dataset,
            operation_name=operation_name,
            num_proc=num_proc,
            cache_file_name=cache_file_name,
        )
    return _restore_source_format(packed, documents)


def _restore_source_format(packed: Dataset, documents: Dataset) -> Dataset:
    """TRL's own restore: the input's format, its format columns joined by the ones the packer added."""
    source_format = documents.format
    added = [name for name in packed.column_names if name not in documents.column_names]
    return packed.with_format(
        source_format["type"],
        columns=source_format["columns"] + added,
        output_all_columns=source_format["output_all_columns"],
        **source_format["format_kwargs"],
    )
