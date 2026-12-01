import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.argv = [__file__, "--module", "halo.kernels.mamba2_triton"]
runpy.run_path(str(Path(__file__).with_name("mamba2_adversarial.py")), run_name="__main__")
