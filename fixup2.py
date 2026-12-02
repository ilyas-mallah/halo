import pathlib

p = pathlib.Path("agent-docs/reference/configuration-reference.md")
lines = p.read_text().splitlines(True)
row = (
    "| `HALO_EP_EXPERT_PLACEMENT` | unset | Path to a JSON table of per layer expert placements: "
    '`{"format": "halo-ep-expert-placement-v1", "num_experts": 128, "ep_size": 8, "layers": {"<block path>": [ids]}}`, '
    "where `layers[path][slot]` is the original expert id that slot holds, a permutation of every id. A placed layer "
    "sends the router's own ids to the same experts on a different rank, so the loss does not move and the busiest "
    "rank carries less; unset is the contiguous layout. The lazy loader reads each placed rank's rows from the table, "
    "and a checkpoint saved under a table holds its experts in slot order, so a resume must pass the same table. "
    "Read when the config is built, at load. |\n"
)
idx = next(i for i, line in enumerate(lines) if line.startswith("| `HALO_EP_CAPACITY_DEDUP`"))
lines.insert(idx + 1, row)
p.write_text("".join(lines))
print("inserted at", idx + 1)
