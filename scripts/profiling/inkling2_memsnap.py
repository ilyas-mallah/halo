#!/usr/bin/env python
"""Peak memory of one kit launch by allocation site: the CUDA allocator's history over one step of
``inkling2-mini-sft-lora-1gpu`` at 4096x5, reduced to bytes by site and by saved-tensor class.

    python scripts/profiling/inkling2_memsnap.py run    OUT --work DIR --memsite PATH/memsite.py [--point 4096x5]
    python scripts/profiling/inkling2_memsnap.py reduce OUT --work DIR --memsite PATH/memsite.py

``run`` downloads the model, copies the tree, switches Halo's torch profiler on for one step on rank 0 in the copy (the
row config gets ``enable_torch_profiler`` and ``profiler_record_memory_snapshot`` keys, the callback factory gets a
CUDA-only profiler with no stacks or memory timeline, and the allocator history keeps 1,000,000 events instead of
100,000) and makes the launch with the kit's own ``compare.py measure``. The allocator's history of the one step lands
in ``mem-trace-rank00.pickle``. ``reduce`` replays it (``memsite.py``'s peak instant and site table) and adds what that
tool does not keep: the live blocks at the peak and at the first moment of the backward, grouped by their whole
python stack (14 frames), each group's class, and the classes' totals. The groups are in the JSON so a class rule can
be redone offline. The tree the copy edits is the head's, so the launch is the head's code plus those three edits.

Nothing here is part of a judged line."""

# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

KIT = "scripts/benchmarks/reference/compare.py"
FACTORY = "halo/callbacks/factory.py"
FACTORY_ANCHOR = "memory_snapshot=args.profiler_record_memory_snapshot,"
FACTORY_EXTRA = (
    " profile_memory=False, export_memory_timeline=False, with_stack=False, record_shapes=False, cpu_activity=False,"  # noqa: E501
)
PROFILING = "halo/diagnostics/profiling.py"
RING_ANCHOR = "_MEMORY_HISTORY_MAX_ENTRIES = 100_000"
RING_ENTRIES = 1_000_000
PROFILER_KEYS = (
    "\nenable_torch_profiler: true\nprofiler_wait: {wait}\nprofiler_warmup: 1\nprofiler_active: 1\n"
    'profiler_ranks: "0"\nprofiler_record_memory_snapshot: true\nprofiler_output_dir: {out}\n'
)
DEPTH = 14

# Saved-tensor classes, first match wins, tried on the group's frames from the innermost out (a frame is the function
# name and its file). Patterns are as specific as the stacks allow; what none matches is "other".
CLASS_RULES = (
    ("loss head", re.compile(r"liger|flce|fused_linear|cross_entropy|lm_head|head_transform", re.I)),
    ("messages (message read)", re.compile(r"message_input|_message|messages", re.I)),
    ("bias plane (relative logits)", re.compile(r"relative_position_bias|relative_states|_relative_|rel_", re.I)),
    ("attention (flex call, sink rescale)", re.compile(r"flex_attention|inkling2_relative_flex|sink_rescale", re.I)),
    (
        "block states (attention residual)",
        re.compile(r"block_residual|attention_residual|block_states|attn_res", re.I),
    ),
    ("expert activation (GLU)", re.compile(r"fused_glu|softcapped|_glu_|glu_combine|swiglu", re.I)),
    ("expert GEMM (output, mat_a)", re.compile(r"grouped_mm|expert_gemm|_expert_proj|_grouped_expert", re.I)),
    ("expert inputs (sorted tokens)", re.compile(r"_sort_tokens|MoEGather|gather_permute|permute|sort_routing", re.I)),
    ("short convolution", re.compile(r"short_convolution|sconv|conv1d", re.I)),
    ("norms and clips", re.compile(r"l2_clip|rms_norm|layer_norm|_rowwise", re.I)),
    ("lora", re.compile(r"lora|peft", re.I)),
    ("checkpoint inputs", re.compile(r"CheckpointFunction|checkpoint", re.I)),
)


def sh(argv: list[str], cwd: Path, env: dict, log: Path, timeout: float) -> tuple[int, float]:
    started = time.time()
    with open(log, "ab") as handle:
        try:
            code = subprocess.run(
                argv, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout, check=False
            ).returncode  # noqa: E501
        except subprocess.TimeoutExpired:
            code = 124
    return code, round(time.time() - started, 1)


def edit_once(path: Path, anchor: str, replacement: str) -> None:
    text = path.read_text()
    if text.count(anchor) != 1:
        raise SystemExit(f"{path}: expected the anchor {anchor!r} once, found {text.count(anchor)} times")
    path.write_text(text.replace(anchor, replacement))


def snapshot_tree(tree: Path, target: Path, config: str, traces: Path, wait: int) -> Path:
    """A copy of ``tree`` that records the allocator's history over one step on rank 0 (see the module docstring)."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(tree, target, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    edit_once(target / FACTORY, FACTORY_ANCHOR, FACTORY_ANCHOR + FACTORY_EXTRA)
    edit_once(target / PROFILING, RING_ANCHOR, f"_MEMORY_HISTORY_MAX_ENTRIES = {RING_ENTRIES}")
    row_config = target / config
    row_config.write_text(row_config.read_text() + PROFILER_KEYS.format(wait=wait, out=traces))
    return target


def check_anchors(tree: Path, row: str) -> None:
    """The three edits' anchors, before anything is downloaded: each must be in the tree exactly once."""
    for relative, anchor in ((FACTORY, FACTORY_ANCHOR), (PROFILING, RING_ANCHOR)):
        found = (tree / relative).read_text().count(anchor)
        if found != 1:
            raise SystemExit(f"SMOKE_FAIL memsnap: {relative} holds the anchor {anchor!r} {found} times")
    if not (tree / "scripts/benchmarks/reference/configs" / f"{row}.yaml").is_file():
        raise SystemExit(f"SMOKE_FAIL memsnap: no row config for {row}")


def run(args) -> int:
    tree, env = Path.cwd(), dict(os.environ)
    check_anchors(tree, args.row)
    load_memsite(args.memsite)
    out, work = Path(args.out), Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    summary: dict = {"row": args.row, "point": args.point, "model": args.model}
    if args.model:
        model, _, revision = args.model.partition("@")
        code, seconds = sh(
            ["hf", "download", model, "--revision", revision, "--quiet"],
            tree,
            env,
            out / "download.log",
            args.download_timeout,
        )  # noqa: E501
        summary["download"] = {"exit": code, "seconds": seconds}
        print("MEMSNAP_DOWNLOAD " + json.dumps(summary["download"]), flush=True)
        if code != 0:
            print("MEMSNAP_RUN " + json.dumps(summary), flush=True)
            return 2
    traces = work / "traces"
    shutil.rmtree(traces, ignore_errors=True)
    traces.mkdir(parents=True)
    config = f"scripts/benchmarks/reference/configs/{args.row}.yaml"
    copy = snapshot_tree(tree, work / "tree", config, traces, args.wait)
    launch = out / "launch"
    launch.mkdir(parents=True, exist_ok=True)
    argv = [
        sys.executable,
        KIT,
        "measure",
        args.row,
        "--point",
        args.point,
        "--root",
        str(work / "ref"),
        "--out",
        str(launch),
        "--timeout",
        str(args.timeout),
    ]  # noqa: E501
    code, seconds = sh(argv, copy, dict(env, PYTHONPATH=str(copy)), launch / "stdout.log", args.timeout + 120)
    tail = (launch / "stdout.log").read_text(errors="replace")[-20000:] if (launch / "stdout.log").is_file() else ""
    summary["launch"] = {
        "exit": code,
        "wall_s": seconds,
        "outcome": "ok" if code == 0 else "does not fit" if "does not fit" in tail else "failed",
    }  # noqa: E501
    measured = launch / "measure.json"
    if measured.is_file():
        data = json.loads(measured.read_text())
        summary["launch"].update(
            {
                k: data[k]
                for k in (
                    "rate",
                    "unit",
                    "seconds",
                    "peak_mem_allocated_gib",
                    "peak_mem_reserved_gib",
                    "time_to_first_step_s",
                    "step1_loss",
                    "last_loss",
                    "gpu_name",
                )
                if k in data
            }
        )  # noqa: E501
    pickles = sorted(traces.rglob("mem-*.pickle"))
    summary["pickles"] = [[str(p), p.stat().st_size] for p in pickles]
    shutil.rmtree(copy, ignore_errors=True)
    (out / "run.json").write_text(json.dumps(summary, indent=1))
    print("MEMSNAP_RUN " + json.dumps(summary), flush=True)
    return 0 if code == 0 and pickles else 3


# --- the reduction ------------------------------------------------------------------------------------------------


def load_memsite(path: str):
    spec = importlib.util.spec_from_file_location("memsite", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["memsite"] = module
    spec.loader.exec_module(module)
    return module


def classify(frames: list[str]) -> str:
    """The class of a group from its frames, innermost first: the first rule any frame (name or file) matches, trying the
    rules in order for each frame from the innermost out, so a block a loss kernel allocates is not called a message."""
    for frame in frames:
        for name, pattern in CLASS_RULES:
            if pattern.search(frame):
                return name
    return "other"


def window_state(memsite, snapshot) -> tuple[list, dict, int]:
    """The window's events, the blocks live when it opened, and the event index of the allocated-bytes peak."""
    events = memsite.device_events(snapshot)
    allocated = {e["addr"] for e in events if e["action"] == "alloc"}
    initial = memsite.persistent_blocks(snapshot, allocated)
    live_in_window: dict = {}
    for event in events:  # a block live before the window and freed in it has no alloc event, only a free
        if event["action"] == "alloc":
            live_in_window[event["addr"]] = True
        elif event["action"] == "free_requested" and not live_in_window.pop(event["addr"], False):
            initial[event["addr"]] = event["size"]
    _, at, _ = memsite.replay(events, initial)
    return events, initial, at


def backward_start(events: list) -> int | None:
    """The index of the first event the autograd engine's backward allocates under, or None."""
    for index, event in enumerate(events):
        if any(f.get("name") in ("_engine_run_backward", "run_backward") for f in event.get("frames") or ()):
            return index
    return None


def grouped(memsite, live: dict, top: int, depth: int = DEPTH) -> dict:
    """Live in-window blocks grouped by their whole stack: bytes, blocks, the sizes, the stack and its class."""
    groups: dict[tuple, dict] = defaultdict(lambda: {"bytes": 0, "blocks": 0, "sizes": Counter()})
    for size, frames in live.values():
        key = tuple(memsite.short(f) for f in frames[:depth]) or ("no stack",)
        group = groups[key]
        group["bytes"] += size
        group["blocks"] += 1
        group["sizes"][size] += 1
    rows = []
    for key, group in sorted(groups.items(), key=lambda item: -item[1]["bytes"]):
        rows.append(
            {
                "bytes": group["bytes"],
                "blocks": group["blocks"],
                "sizes": [[s, c] for s, c in group["sizes"].most_common(4)],
                "class": classify(list(key)),
                "frames": list(key),
            }
        )  # noqa: E501
    totals: Counter = Counter()
    for row in rows:
        totals[row["class"]] += row["bytes"]
    return {
        "in_window_bytes": sum(r["bytes"] for r in rows),
        "groups": len(rows),
        "class_bytes": dict(totals.most_common()),
        "top": rows[:top],
    }  # noqa: E501


def reduce_snapshot(memsite, snapshot: dict, top: int = 60, group_top: int = 300) -> dict:
    """``memsite.analyze_snapshot`` plus the stack groups and classes at the peak and at the start of the backward."""
    standard = memsite.analyze_snapshot(snapshot, top)
    if "error" in standard:
        return standard
    events, initial, at = window_state(memsite, snapshot)
    live, held = memsite.replay(events, initial, stop=at)
    deep = {
        "peak": {
            "event_index": at,
            "held_before_window_bytes": sum(held.values()),
            **grouped(memsite, live, group_top),
        }
    }
    start = backward_start(events)
    if start is not None:
        live_b, held_b = memsite.replay(events, initial, stop=max(start - 1, -1))
        deep["backward_start"] = {
            "event_index": start,
            "held_before_window_bytes": sum(held_b.values()),
            **grouped(memsite, live_b, group_top),
        }  # noqa: E501
    return {"standard": standard, "deep": deep}


def reduce(args) -> int:
    memsite = load_memsite(args.memsite)
    out, work = Path(args.out), Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    pickles = sorted((work / "traces").rglob("mem-*.pickle"))
    if not pickles:
        print("MEMSNAP_REDUCE " + json.dumps({"ok": False, "error": "no mem-*.pickle under the traces directory"}))
        return 2
    import pickle

    summary: dict = {"ok": True, "files": []}
    for path in pickles:
        began = time.time()
        with open(path, "rb") as handle:
            snapshot = pickle.load(handle)  # noqa: S301, written by this job's own launch
        result = reduce_snapshot(memsite, snapshot, args.top, args.group_top)
        (out / f"{path.stem}.reduced.json").write_text(json.dumps(result, indent=1, default=str))
        standard = result.get("standard", result)
        gib = lambda n: round(n / 2**30, 3)  # noqa: E731
        entry = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "seconds": round(time.time() - began, 1),
            "events": standard.get("events"),
            "ring_full": standard.get("events", 0) >= RING_ENTRIES,
        }  # noqa: E501
        if "peak_allocated_bytes" in standard:
            entry.update(
                {
                    "peak_gib": gib(standard["peak_allocated_bytes"]),
                    "held_before_window_gib": gib(standard["held_before_window_bytes"]),
                    "held_in_window_gib": gib(standard["held_in_window_bytes"]),
                    "peak_at_fraction": standard["peak_at_fraction"],
                    "phase_gib": {k: gib(v) for k, v in standard["phase_bytes"].items()},
                    "top_sites": [[s["site"], gib(s["bytes"]), s["blocks"]] for s in standard["sites"][:10]],
                }
            )  # noqa: E501
            for name in ("peak", "backward_start"):
                part = result["deep"].get(name)
                if part:
                    entry[f"classes_{name}_gib"] = {k: gib(v) for k, v in part["class_bytes"].items()}
        else:
            summary["ok"] = False
            entry["error"] = standard.get("error")
        if path.stat().st_size <= args.keep_mb << 20:
            shutil.copy(path, out / path.name)
        summary["files"].append(entry)
    print("MEMSNAP_REDUCE " + json.dumps(summary, separators=(",", ":")), flush=True)
    return 0 if summary["ok"] else 2


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    two = commands.add_parser("reduce")
    for sub in (one, two):
        sub.add_argument("out")
        sub.add_argument("--work", required=True)
        sub.add_argument("--memsite", required=True, help="path of memsite.py")
    one.add_argument("--row", default="inkling2-mini-sft-lora-1gpu")
    one.add_argument("--point", default="4096x5")
    one.add_argument("--model", default="")
    one.add_argument(
        "--wait", type=int, default=18, help="profiler steps skipped before the one recorded (the row runs 25)"
    )
    one.add_argument("--timeout", type=int, default=900)
    one.add_argument("--download-timeout", type=int, default=1200)
    two.add_argument("--top", type=int, default=60)
    two.add_argument("--group-top", type=int, default=300)
    two.add_argument(
        "--keep-mb", type=int, default=300, help="copy the raw pickle beside the results when it is at most this big"
    )  # noqa: E501
    args = parser.parse_args(argv)
    return run(args) if args.command == "run" else reduce(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
