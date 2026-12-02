"""The SM pin of the DeepEP dispatch and combine, sized by the rows a step carries: one SM per ``tokens_per_sm``
rows, between 8 SMs and the estimator's count. It is fed the capacity every rank reads from one all-reduce, so the pin
is uniform across ranks. A pin of 0 in the knob leaves the estimator's count alone."""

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
