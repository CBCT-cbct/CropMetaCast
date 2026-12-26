"""Shared helpers of cropmetacast.prepare: external tools, logging, cached steps and file utilities."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LOGGER_NAME = "cropmetacast.prepare"
log = logging.getLogger(LOGGER_NAME)


class PrepareError(RuntimeError):
    """An error the user can act on (missing tool, unreadable input, failed download, ...)."""


# Tools, the minimum version tested and how to install them.
TOOLS = {
    "minimap2": ("2.24", "minimap2"),
    "bwa-mem2": ("2.2.1", "bwa-mem2"),
    "samtools": ("1.17", "samtools"),
    "bcftools": ("1.17", "bcftools"),
    "bgzip": ("1.17", "htslib"),
    "tabix": ("1.17", "htslib"),
    "kallisto": ("0.50.1", "kallisto"),
    "prefetch": ("3.0", "sra-tools"),
    "fasterq-dump": ("3.0", "sra-tools"),
    "fastp": ("0.23", "fastp"),
    "beagle": ("5.4", "beagle"),
}

INSTALL_HINT = (
    "Install the raw-data tools with conda/mamba:\n"
    "    mamba env create -f environment.yml && mamba activate cropmetacast\n"
    "or add the missing package to an existing environment:\n"
    "    mamba install -c conda-forge -c bioconda {package}\n"
    "or run inside the container described by Dockerfile / cropmetacast.def.\n"
    "A tool outside PATH can be given with the environment variable CROPMETACAST_{env}=/path/to/{tool}."
)


def tool_path(name: str, required: bool = True) -> str | None:
    env = "CROPMETACAST_" + name.upper().replace("-", "_")
    candidate = os.environ.get(env)
    if candidate and Path(candidate).is_file():
        return candidate
    found = shutil.which(name)
    if not found:
        # Tools installed next to the running interpreter (conda env not activated).
        sibling = Path(sys.executable).parent / name
        if sibling.is_file():
            found = str(sibling)
    if found or not required:
        return found
    package = TOOLS.get(name, ("", name))[1]
    raise PrepareError(f"Required tool '{name}' was not found.\n" + INSTALL_HINT.format(
        package=package, env=name.upper().replace("-", "_"), tool=name))


def require(*names: str) -> dict:
    missing = [n for n in names if tool_path(n, required=False) is None]
    if missing:
        packages = sorted({TOOLS.get(n, ("", n))[1] for n in missing})
        raise PrepareError("Required tools not found: " + ", ".join(missing) + "\n" + INSTALL_HINT.format(
            package=" ".join(packages), env=missing[0].upper().replace("-", "_"), tool=missing[0]))
    return {n: tool_path(n) for n in names}


def tool_version(name: str) -> str:
    path = tool_path(name, required=False)
    if not path:
        return "not found"
    for args in (["--version"], ["version"], []):
        try:
            res = subprocess.run([path] + args, capture_output=True, text=True, timeout=30)
        except Exception:  # pragma: no cover - exotic failures
            continue
        text = (res.stdout or "") + (res.stderr or "")
        for line in text.splitlines():
            line = line.strip()
            if line and any(ch.isdigit() for ch in line) and "aunch" not in line and "Looking" not in line:
                return line[:120]
    return "unknown"


def tool_report(names=None) -> dict:
    names = names or [n for n in TOOLS if n not in ("tabix",)]
    return {n: {"path": tool_path(n, required=False), "version": tool_version(n),
                "minimum_tested": TOOLS[n][0], "conda_package": TOOLS[n][1]} for n in names}


def setup_logging(out_dir: Path, verbose: bool = False) -> Path:
    logs = Path(out_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / "prepare.log"
    log.setLevel(logging.DEBUG)
    for h in list(log.handlers):
        if getattr(h, "_cmc_prepare", False):
            log.removeHandler(h)
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    fh._cmc_prepare = True
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(logging.Formatter("[prepare] %(message)s"))
    sh._cmc_prepare = True
    log.addHandler(fh)
    log.addHandler(sh)
    log.propagate = False
    return path


def run(cmd, *, stdout=None, stdin=None, cwd=None, check=True, log_file: Path | None = None, env=None):
    """Run one command (list) or a shell pipeline (str, run with bash -o pipefail)."""
    shell = isinstance(cmd, str)
    text = cmd if shell else " ".join(shlex.quote(str(c)) for c in cmd)
    log.debug("RUN %s", text)
    start = time.time()
    stderr_target = open(log_file, "ab") if log_file else subprocess.PIPE
    try:
        if shell:
            res = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], stdout=stdout, stdin=stdin,
                                 stderr=stderr_target, cwd=cwd, env=env)
        else:
            res = subprocess.run([str(c) for c in cmd], stdout=stdout, stdin=stdin, stderr=stderr_target,
                                 cwd=cwd, env=env)
    finally:
        if log_file:
            stderr_target.close()
    elapsed = time.time() - start
    if check and res.returncode != 0:
        tail = ""
        if log_file and Path(log_file).exists():
            tail = Path(log_file).read_text(errors="replace")[-2000:]
        elif res.stderr:
            tail = res.stderr.decode(errors="replace")[-2000:]
        raise PrepareError(f"Command failed (exit {res.returncode}): {text}\n{tail}")
    log.debug("DONE in %.1f s", elapsed)
    return res


def file_md5(path, block=8 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path, block=8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def params_key(params: dict) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Step:
    """A cached step: outputs are kept, with a marker holding the parameters, so a re-run skips it.

    with Step(marker, params) as step:
        if not step.done:
            ... write outputs ...
    The marker is written only when the block finishes without an exception.
    """

    def __init__(self, marker: Path, params: dict, outputs=()):
        self.marker = Path(marker)
        self.params = params
        self.outputs = [Path(p) for p in outputs]
        self.key = params_key(params)  # fixed here: details added to params later do not change it
        self.done = False
        if self.marker.exists():
            try:
                saved = json.loads(self.marker.read_text())
                self.done = saved.get("key") == self.key and all(p.exists() for p in self.outputs)
            except (OSError, ValueError):
                self.done = False
        if self.done:
            log.debug("cached: %s", self.marker.name)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None and not self.done:
            self.marker.parent.mkdir(parents=True, exist_ok=True)
            self.marker.write_text(json.dumps({"key": self.key, "params": self.params,
                                               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, default=str))
        return False


def atomic_path(path: Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".tmp")


def commit(tmp: Path, final: Path):
    os.replace(tmp, final)


def free_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def check_space(path: Path, need: int, what: str):
    free = free_bytes(path)
    if free < need:
        raise PrepareError(f"Not enough disk space for {what}: about {need/1e9:.1f} GB needed, "
                           f"{free/1e9:.1f} GB free under {path}. Use --tmp-dir/--cache-dir on a larger disk.")
    if free < need * 1.5:
        log.warning("Disk space is tight for %s: %.1f GB needed, %.1f GB free.", what, need / 1e9, free / 1e9)


@contextmanager
def workdir(path: Path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    yield path


def open_text(path):
    import gzip
    path = str(path)
    if path.endswith((".gz", ".bgz")):
        return gzip.open(path, "rt")
    return open(path, "rt")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
