import pathlib

p = pathlib.Path("halo/distributed/expert_parallel/placement.py")
s = p.read_text()
old = "    def local_rows(self, first_slot: int) -> list[int]:"
new = "    def local_rows(self, first_slot: int) -> tuple[int, ...]:"
assert old in s
s = s.replace(old, new)
old = "        return self._row[first_slot : first_slot + self.experts_per_rank].tolist()"
new = "        return tuple(self._row[first_slot : first_slot + self.experts_per_rank].tolist())"
assert old in s
s = s.replace(old, new)
p.write_text(s)

q = pathlib.Path("halo/model_loading/parallel/lazy_plan.py")
t = q.read_text()
pairs = [
    (
        "def _classify(self, model_key: str) -> tuple[WeightAction, int, int, int, list[int] | None]:",
        "def _classify(self, model_key: str) -> tuple[WeightAction, int, int, int, tuple[int, ...] | None]:",
    ),
    (
        "def _placed_rows(self, model_key: str) -> list[int] | None:",
        "def _placed_rows(self, model_key: str) -> tuple[int, ...] | None:",
    ),
    ("    def _placement_of(self, model_key: str):", "    def _placement_of(self, model_key: str) -> ExpertPlacement | None:"),
    (
        "from halo.distributed.expert_parallel.config import EPConfig",
        "from halo.distributed.expert_parallel.config import EPConfig\n"
        "from halo.distributed.expert_parallel.placement import ExpertPlacement",
    ),
]
for old, new in pairs:
    assert old in t, old
    t = t.replace(old, new, 1)
q.write_text(t)
print("ok")
