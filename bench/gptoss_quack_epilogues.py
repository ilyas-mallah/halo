"""gpt-oss forward expert epilogues for quack 0.6.4 (Apache-2.0, https://github.com/Dao-AILab/quack).

Module level on purpose: quack mints and caches an epilogue kernel by the identity of its function, and a mod with an
importable module anchor is the form its async compile workers can rebuild. Both use the library's own ``swiglu_oai``
with ``limit=7.0`` (the gpt-oss clamp: gate clamped above only, up clamped both sides, gate times sigmoid(1.702 gate)
times up plus one) on the fp32 accumulator. The library's backward twin is ``quack.epilogue.library.dswiglu_oai_moe_mod``.
"""

from quack.activation import swiglu_oai
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import pack, unpack


@gemm_epilogue(outputs=("postact",), mode="acc_pair")
def swiglu_oai_limit_bias_mod(acc, bias):
    """acc is [gate0, up0, gate1, up1, ...] per row; bias is the interleaved per expert rowvec; D keeps the preactivation."""
    v = acc + bias
    g, u = unpack(v)
    return {"D": pack(g, u), "postact": swiglu_oai(g, u, limit=7.0)}


@gemm_epilogue(outputs=("postact",), mode="acc_pair")
def swiglu_oai_limit_mod(acc):
    g, u = unpack(acc)
    return {"D": pack(g, u), "postact": swiglu_oai(g, u, limit=7.0)}
