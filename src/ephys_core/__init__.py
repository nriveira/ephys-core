"""ephys-core: the shared library behind the ephys analysis repos.

Loading (Open Ephys binary, CSV/NPY/NPZ), probe geometry, channel quality, filters and spectra, CSD,
SWR / theta / dentate-spike / stimulus detectors, phase, triggered averages, spikes and sorting, plus
``paths`` (where the data root is) and ``report`` (HTML figure pages). The browser viewer is an
optional extra: ``ephys_core.viewer`` (``pip install "ephys-core[viewer]"``, run ``ephys-viewer``).

The ``@analysis`` decorator lives in ``ephys_core.analysis`` (imported here as a submodule, not
re-exported, so the module name stays usable).
"""

from . import analysis  # noqa: F401  (submodule; keep the name bound to the module)
from . import channels, csd, detect, features, paths, probe, review, signal, spikes, tracking  # noqa: F401
from .analysis import REGISTRY, Param, Result, Trace
from .io import TimeSeries, load, load_csv, load_npy, load_npz, load_openephys, synthetic
from .paths import DataRootNotFound, data, data_root

__version__ = "0.1.0"

__all__ = [
    "TimeSeries", "load", "load_csv", "load_npy", "load_npz", "load_openephys", "synthetic",
    "REGISTRY", "Param", "Result", "Trace", "analysis",
    "data", "data_root", "DataRootNotFound",
]
