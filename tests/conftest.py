"""Test configuration.

Set CROPMETACAST_MODELS to the unpacked PlantMPA models record before running the tests.
On managed Windows workspaces where pytest's private temporary directories lose inherited
permissions, set CROPMETACAST_TEST_TMP to a writable folder; temporary test folders are then
created there with ordinary inherited permissions (short names keep paths below the
Windows 260-character limit).
"""
import os
from pathlib import Path
from uuid import uuid4
import pytest

_ROOT = os.environ.get("CROPMETACAST_TEST_TMP")

if _ROOT:
    class ArtifactTempFactory:
        def __init__(self):
            self.root = Path(_ROOT) / uuid4().hex[:8]
            self.root.mkdir(parents=True, exist_ok=True)

        def mktemp(self, basename, numbered=True):
            if Path(basename).name != basename or basename in {".", ".."}:
                raise ValueError("Test folder names must be a single safe file name.")
            path = self.root / (basename + ("_" + uuid4().hex[:10] if numbered else ""))
            path.mkdir(parents=True, exist_ok=True)
            return path

        def getbasetemp(self):
            return self.root

    @pytest.fixture(scope="session")
    def tmp_path_factory():
        return ArtifactTempFactory()

    @pytest.fixture
    def tmp_path(tmp_path_factory, request):
        name = "".join(c if c.isalnum() or c == "_" else "_" for c in request.node.name)[:40]
        return tmp_path_factory.mktemp(name)
