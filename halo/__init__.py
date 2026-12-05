"""Process-wide defaults that must be set before torch and transformers import."""

import os

from halo.env import apply_expandable_segments, apply_max_connections, env_positive_int
from halo.log import configure_root_logging

# Tokenizer parallelism deadlocks against dataset multiprocessing; setdefault so a user export wins.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
configure_root_logging()

# The caching allocator reads its conf at the first allocation, so the guard has to precede torch. It is a per tree
# default: a run starts the halo of the tree it was launched from, so the base side, exported from the base commit,
# never reaches this line.
apply_expandable_segments()

# The driver latches the connection count when CUDA first initializes, which no import above this line does.
apply_max_connections()

import torch  # noqa: E402  after the logging setup above

# One CPU thread per rank: ranks share a host and compute runs on the GPU, so extra threads contend.
torch.set_num_threads(env_positive_int("HALO_TORCH_NUM_THREADS", 1))

import transformers  # noqa: E402

transformers.logging.set_verbosity_info()
transformers.logging.enable_default_handler()
transformers.logging.enable_explicit_format()

# Must precede any transformers modeling import, which binds the hub-kernel fallback factory at import time.
import halo.kernels.hub_kernel_dispatch  # noqa: E402, F401
