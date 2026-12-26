"""Locations of the model repository and optional local data. No credentials or network access.

Model cards and parameter files are distributed separately (PlantMPA models record). Point the
package at the unpacked record with the environment variable CROPMETACAST_MODELS, or call
set_models_dir(). Paths are resolved when they are used, so the setting can change at run time.
"""
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SEED = 20261023
_DEFAULT_NAME = "PlantMPA_models_v1.0"


def models_dir() -> Path:
    env = os.environ.get("CROPMETACAST_MODELS")
    if env:
        return Path(env).expanduser().resolve()
    for candidate in (Path.cwd() / _DEFAULT_NAME, Path.home() / _DEFAULT_NAME):
        if (candidate / "registry").is_dir():
            return candidate
    return Path.cwd() / _DEFAULT_NAME


def set_models_dir(path) -> Path:
    """Use the models folder `path`: an unpacked models record (with registry/) or the output folder of
    cropmetacast train (its models/ subfolder holds the trained models in the same layout)."""
    p = Path(path).expanduser().resolve()
    if not (p / "registry").is_dir() and (p / "models" / "registry").is_dir():
        p = p / "models"
    os.environ["CROPMETACAST_MODELS"] = str(p)
    return models_dir()


def data_dir():
    """Optional directory with the public CUBIC panel matrices (used only for line-ID lookup)."""
    env = os.environ.get("CROPMETACAST_DATA")
    return Path(env).expanduser().resolve() if env else None


class _LazyPath(os.PathLike):
    """A path below a root that is looked up each time the path is used."""

    def __init__(self, root, parts=()):
        self._root, self._parts = root, tuple(parts)

    def _path(self):
        base = self._root()
        if base is None:
            raise FileNotFoundError("CROPMETACAST_DATA is not set; local CUBIC panel data are not configured.")
        return base.joinpath(*self._parts)

    def __truediv__(self, other):
        return _LazyPath(self._root, self._parts + (str(other),))

    def __fspath__(self):
        return str(self._path())

    def __str__(self):
        return str(self._path())

    def __repr__(self):
        return "LazyPath(%r)" % (self._parts,)

    def with_suffix(self, suffix):
        parts = list(self._parts)
        parts[-1] = str(Path(parts[-1]).with_suffix(suffix))
        return _LazyPath(self._root, parts)

    def __getattr__(self, name):
        return getattr(self._path(), name)


MODELS_DIR = _LazyPath(models_dir)
REGISTRY_DIR = MODELS_DIR / "registry"


def card_file(card_path):
    """Index entries give card paths relative to the registry folder (cards/...) or to the release root
    (registry/cards/...); both are accepted."""
    p = str(card_path).replace("\\", "/")
    return Path(MODELS_DIR) / p if p.startswith("registry/") else Path(REGISTRY_DIR) / p
RESOURCES_DIR = MODELS_DIR / "resources" / "maize"
DATA_ROOT = _LazyPath(data_dir)
OUTPUT_DIR = _LazyPath(lambda: Path(os.environ.get("CROPMETACAST_OUTPUT", Path.cwd() / "cropmetacast_results")))


def resolve(path) -> Path:
    """Card paths are relative to the models record; absolute paths are used as given."""
    p = Path(path)
    return p if p.is_absolute() else Path(MODELS_DIR) / p
