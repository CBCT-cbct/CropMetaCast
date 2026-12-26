"""CropMetaCast: per-metabolite prediction of crop metabolite levels from genotype and transcriptome."""
import os

# Set before importing numerical libraries. A caller may use up to six threads.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    try:
        _requested = int(os.environ.get(_name, "1"))
        _value = max(1, min(6, _requested))
    except ValueError:
        _value = 1
    os.environ[_name] = str(_value)

__version__ = "1.0.0"
from . import multispecies as _multispecies  # noqa: F401,E402  (importing it routes the rice and canola cards)
