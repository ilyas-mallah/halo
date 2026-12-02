"""The SM pin of the DeepEP dispatch and combine, sized by the rows a step carries.

``num_sms`` is the share of the multiprocessor DeepEP's kernels hold for the length of the dispatch and the
combine. The estimator pinned at ``af9a040`` sizes it from the expert count and the top-k alone, so a 1k step
and a 16k step take the same pin: at the small points the kernels hold SMs the step's compute could use, and
above a few thousand rows a larger pin buys no shorter copy, because the wire is the limit and not the grid.

``pin_num_sms`` scales the estimator's count by the rows this forward carries, one SM per ``tokens_per_sm``
rows, floored so a short step still fills the copy, and capped at the estimator's count. It is fed the
capacity the forward resolved, which every rank reads from one all-reduce, so the pin is uniform across ranks
without a collective of its own. A pin of 0 in the knob leaves the estimator's count alone.
"""

from __future__ import annotations

import math

# A short step still spreads its copy over this many SMs: below it the dispatch is latency, not bandwidth.
DEFAULT_MIN_NUM_SMS = 8


def pin_num_sms(theoretical: int, rows: int, tokens_per_sm: int, min_num_sms: int = DEFAULT_MIN_NUM_SMS) -> int:
    """The pin for a forward carrying ``rows`` rows a rank: one SM per ``tokens_per_sm`` rows, between
    ``min_num_sms`` and ``theoretical``. ``tokens_per_sm`` of 0 returns ``theoretical`` unchanged."""
    if tokens_per_sm <= 0 or theoretical <= 0:
        return theoretical
    wanted = math.ceil(max(rows, 0) / tokens_per_sm)
    floor = min(theoretical, min_num_sms)
    return max(floor, min(theoretical, wanted))
