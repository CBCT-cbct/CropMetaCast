"""Reference genomes, transcript sets and their indexes, downloaded once and kept in a cache.

Cache: --cache-dir, else $CROPMETACAST_CACHE, else ~/.cache/cropmetacast. Each file records where it came from and
its checksum in references.lock.json next to it.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import catalog
from ._util import PrepareError, Step, check_space, file_sha256, log, run, tool_path
from .download import fetch, http_get_text


def cache_root(cache_dir=None) -> Path:
    root = cache_dir or os.environ.get("CROPMETACAST_CACHE") or (Path.home() / ".cache" / "cropmetacast")
    root = Path(root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _lock(dir_: Path, entry: dict):
    path = Path(dir_) / "references.lock.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[entry["file"]] = {**entry, "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.write_text(json.dumps(data, indent=1))


def bsd_sum(path: Path) -> tuple[int, int] | None:
    """Checksum and 1-KB block count as printed by `sum` (BSD algorithm, used in Ensembl CHECKSUMS files)."""
    exe = tool_path("sum", required=False)
    if not exe:
        return None
    res = subprocess.run([exe, "-r", str(path)], capture_output=True, text=True)
    if res.returncode != 0:
        res = subprocess.run([exe, str(path)], capture_output=True, text=True)
    parts = res.stdout.split()
    return (int(parts[0]), int(parts[1])) if len(parts) >= 2 else None


def _verify_ensembl(path: Path, checksums_url: str | None) -> str:
    if not checksums_url:
        return "not checked (no checksum list)"
    try:
        listing = http_get_text(checksums_url)
    except PrepareError as exc:
        log.warning("could not read %s: %s", checksums_url, exc)
        return "not checked (checksum list unavailable)"
    want = None
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == path.name.replace(".download", ""):
            want = (int(parts[0]), int(parts[1]))
    if want is None:
        return "not checked (file not in checksum list)"
    got = bsd_sum(path)
    if got is None:
        return "not checked (no `sum` command)"
    if got != want:
        path.unlink(missing_ok=True)
        raise PrepareError(f"Checksum mismatch for {path.name} (Ensembl CHECKSUMS {want}, file {got}); "
                           "the download was removed, re-run to fetch it again.")
    return "Ensembl CHECKSUMS (BSD sum) ok"


def _bgzip_fasta(src: Path, dest: Path, threads: int):
    """Re-compress a FASTA (plain or gzip) as BGZF and index it (.fai, .gzi)."""
    tmp = dest.with_name(dest.name + ".tmp")
    cat = f"gzip -dc {src!s}" if str(src).endswith(".gz") else f"cat {src!s}"
    run(f"{cat} | {tool_path('bgzip')} -@ {max(1, threads)} -c > {tmp!s}")
    os.replace(tmp, dest)
    for ext in (".fai", ".gzi"):
        Path(str(dest) + ext).unlink(missing_ok=True)
    run([tool_path("samtools"), "faidx", str(dest)])


def _is_bgzf(path: Path) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(18)
    return len(head) >= 16 and head[:4] == b"\x1f\x8b\x08\x04" and head[12:14] == b"BC"


def fasta_names(fai: Path) -> dict:
    out = {}
    with open(fai) as fh:
        for line in fh:
            name, length = line.split("\t")[:2]
            out[name] = int(length)
    return out


def ensure_genome(species: str, cache_dir=None, fasta: str | None = None, threads: int = 4) -> dict:
    """The genome FASTA (BGZF + .fai) of the assembly the model markers use, or a user-supplied FASTA."""
    info = catalog.species_info(species)
    g = info["genome"]
    root = cache_root(cache_dir) / info["key"] / "genome"
    root.mkdir(parents=True, exist_ok=True)
    if fasta:
        src = Path(fasta).expanduser().resolve()
        if not src.exists():
            raise PrepareError(f"Reference FASTA not found: {src}")
        if (src.suffix != ".gz" or _is_bgzf(src)) and Path(str(src) + ".fai").exists():
            target = src
        else:
            target = root / ("user_" + re.sub(r"\.(fa|fasta|fna)(\.gz)?$", "", src.name) + ".fa.bgz")
            with Step(Path(str(target) + ".done"), {"src": str(src), "size": src.stat().st_size}, [target]) as st:
                if not st.done:
                    _bgzip_fasta(src, target, threads)
        return {"fasta": target, "assembly": f"user supplied ({src.name})", "aliases": g.get("aliases", {}),
                "source": str(src), "check": "user supplied"}
    url = g["urls"][0]
    name = Path(url).name
    final = root / re.sub(r"\.(fa|fasta)\.gz$", ".fa.bgz", name)
    marker = Path(str(final) + ".done")
    with Step(marker, {"url": url}, [final, Path(str(final) + ".fai")]) as st:
        if not st.done:
            check_space(root, int(g["approx_bytes"] * 1.6), f"the {g['assembly']} genome")
            raw = None
            for candidate in g["urls"]:
                try:
                    raw = fetch(candidate, root / Path(candidate).name)
                    url = candidate
                    break
                except PrepareError as exc:
                    log.warning("genome download from %s failed: %s", candidate, exc)
            if raw is None:
                raise PrepareError(f"Could not download the {g['assembly']} genome from {g['urls']}.")
            check = _verify_ensembl(raw, g.get("checksums")) if url == g["urls"][0] else "not checked (mirror)"
            log.info("preparing %s genome (BGZF + faidx)", g["assembly"])
            _bgzip_fasta(raw, final, threads)
            _lock(root, {"file": final.name, "url": url, "assembly": g["assembly"], "check": check,
                         "sha256_bgzf": file_sha256(final)})
            raw.unlink(missing_ok=True)
            Path(str(raw) + ".ok").unlink(missing_ok=True)
    lock = json.loads((root / "references.lock.json").read_text()).get(final.name, {}) if (root / "references.lock.json").exists() else {}
    return {"fasta": final, "assembly": g["assembly"], "aliases": g.get("aliases", {}), "source": lock.get("url", url),
            "check": lock.get("check", "")}


def ensure_transcripts(species: str, cache_dir=None, fasta: str | None = None, models_dir=None) -> dict:
    """Transcript FASTA for kallisto: user-supplied, from the models record (maize) or downloaded (rice, canola)."""
    info = catalog.species_info(species)
    t = info["transcripts"]
    if fasta:
        src = Path(fasta).expanduser().resolve()
        if not src.exists():
            raise PrepareError(f"Transcript FASTA not found: {src}")
        return {"fasta": src, "name": f"user supplied ({src.name})", "gene_key": None, "check": "user supplied"}
    if t.get("models_record"):
        from ..config import models_dir as _models_dir
        base = Path(models_dir) if models_dir else _models_dir()
        src = base / t["models_record"]
        if not src.exists():
            raise PrepareError(f"{t['models_record']} was not found in the models record at {base}; "
                               "set --models-dir or CROPMETACAST_MODELS.")
        root = cache_root(cache_dir) / info["key"] / "transcripts"
        root.mkdir(parents=True, exist_ok=True)
        stamp = root / (src.name + ".sha256ok")
        check = "sha256 of uncompressed FASTA ok"
        if not stamp.exists() or stamp.read_text().strip() != str(src.stat().st_size):
            import hashlib
            h = hashlib.sha256()
            with gzip.open(src, "rb") as fh:
                for block in iter(lambda: fh.read(8 << 20), b""):
                    h.update(block)
            if h.hexdigest() != t["sha256_uncompressed"]:
                raise PrepareError(f"{src} does not match the SHA-256 recorded for the models' transcript set.")
            stamp.write_text(str(src.stat().st_size))
        return {"fasta": src, "name": t["name"], "gene_key": t.get("gene_key"), "check": check}
    root = cache_root(cache_dir) / info["key"] / "transcripts"
    root.mkdir(parents=True, exist_ok=True)
    url = t["urls"][0]
    dest = root / Path(url).name
    if not (dest.exists() and Path(str(dest) + ".ok").exists()):
        fetch(url, dest)
        check = _verify_ensembl(dest, t.get("checksums"))
        _lock(root, {"file": dest.name, "url": url, "check": check, "sha256": file_sha256(dest)})
    lock = json.loads((root / "references.lock.json").read_text()).get(dest.name, {})
    return {"fasta": dest, "name": t["name"], "gene_key": t.get("gene_key"), "check": lock.get("check", "")}


def transcript_gene_map(fasta: Path, key: str | None) -> dict:
    """transcript ID -> gene ID read from Ensembl-style FASTA headers (key 'gene' or 'gene_symbol')."""
    if not key:
        return {}
    out = {}
    opener = gzip.open if str(fasta).endswith(".gz") else open
    pat = re.compile(rf"(?:^|\s){re.escape(key)}:(\S+)")
    with opener(fasta, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                tid = line[1:].split()[0]
                m = pat.search(line)
                if m:
                    out[tid] = m.group(1)
    return out


def minimap2_index(fasta: Path, preset: str, threads: int) -> Path:
    mmi = Path(str(fasta) + f".{preset}.mmi")
    with Step(Path(str(mmi) + ".done"), {"fasta": str(fasta), "preset": preset, "size": Path(fasta).stat().st_size}, [mmi]) as st:
        if not st.done:
            log.info("building minimap2 index (%s) for %s", preset, Path(fasta).name)
            tmp = Path(str(mmi) + ".tmp")
            run([tool_path("minimap2"), "-x", preset, "-t", str(threads), "-d", str(tmp), str(fasta)])
            os.replace(tmp, mmi)
    return mmi


def bwa_mem2_index(fasta: Path) -> Path:
    prefix = Path(str(fasta))
    done = Path(str(prefix) + ".bwamem2.done")
    with Step(done, {"fasta": str(fasta)}, [Path(str(prefix) + ".bwt.2bit.64")]) as st:
        if not st.done:
            log.info("building bwa-mem2 index for %s (needs about 28x the genome size in memory)", Path(fasta).name)
            run([tool_path("bwa-mem2"), "index", str(fasta)])
    return prefix


def kallisto_index(fasta: Path, threads: int, cache_dir=None, kmer: int = 31) -> Path:
    root = cache_root(cache_dir) / "kallisto"
    root.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"\.(fa|fasta|fna)(\.gz)?$", "", Path(fasta).name)
    idx = root / f"{stem}.k{kmer}.idx"
    with Step(Path(str(idx) + ".done"), {"fasta": str(fasta), "size": Path(fasta).stat().st_size, "k": kmer}, [idx]) as st:
        if not st.done:
            log.info("building kallisto index for %s", Path(fasta).name)
            tmp = Path(str(idx) + ".tmp")
            # without -T, kallisto index works in ./tmp and removes that folder afterwards: keep its temporary folder next
            # to the index instead, so the working directory need not be writable and a folder named tmp there is left alone
            run([tool_path("kallisto"), "index", "-k", str(kmer), "-t", str(threads), "-T", str(idx) + ".tmpdir",
                 "-i", str(tmp), str(fasta)])
            os.replace(tmp, idx)
    return idx


def chrom_map(model_chroms, ref_names: dict, aliases: dict) -> dict:
    """model chromosome name -> reference sequence name."""
    out = {}
    for c in model_chroms:
        c = str(c)
        for candidate in (c, aliases.get(c), c.removeprefix("chr"), c.removeprefix("chr").lstrip("0"),
                          "chr" + c, "Chr" + c.removeprefix("chr")):
            if candidate and candidate in ref_names:
                out[c] = candidate
                break
    return out


# RIPR pan-transcriptome (Harper et al. 2012; Havlickova et al. 2018): Darmor-bzh (Bna), B. oleracea TO1000 (Bo)
# and B. rapa Chiifu v2.0 (Cab) gene models. Checked against the RIPR marker IDs (gene:position:reference base):
# every marker on a gene present in these sources has its named base at that CDS position.
RIPR_SOURCES = {
    "Bna": {"url": "https://ftp.ebi.ac.uk/ensemblgenomes/pub/plants/release-63/fasta/brassica_napus/cds/"
                   "Brassica_napus.AST_PRJEB5043_v1.cds.all.fa.gz",
            "checksums": "https://ftp.ebi.ac.uk/ensemblgenomes/pub/plants/release-63/fasta/brassica_napus/cds/CHECKSUMS",
            "key": "gene_symbol"},
    "Bo": {"url": "https://ftp.ebi.ac.uk/ensemblgenomes/pub/plants/release-63/fasta/brassica_oleracea/cds/"
                  "Brassica_oleracea.BOL.cds.all.fa.gz",
           "checksums": "https://ftp.ebi.ac.uk/ensemblgenomes/pub/plants/release-63/fasta/brassica_oleracea/cds/CHECKSUMS",
           "key": "id"},
    "Cab": {"url": "http://www.yorknowledgebase.info/files/Brapa_cds.zip", "key": "id",
            "sha256": "1b895e72f9865c9ef0d0606191c404ffd3d8e839fc966cc1dd3efa039e636889"},
}
# SHA-256 of the rebuilt FASTA (111,331 sequences, RIPR_T_ids order) when made from the sources above.
RIPR_PANTRANSCRIPTOME_SHA256 = "c2a215e2a8cc698b4740d68d6ea62589c34273e045413652cf29afb76ac63b67"


def _read_fasta_by(path: Path, key: str) -> dict:
    import zipfile
    seqs, name, buf = {}, None, []

    def lines():
        if str(path).endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                member = next(n for n in z.namelist() if re.search(r"\.(fa|fasta|fna)$", n))
                with z.open(member) as fh:
                    for raw in fh:
                        yield raw.decode()
        else:
            opener = gzip.open if str(path).endswith(".gz") else open
            with opener(path, "rt") as fh:
                yield from fh

    for line in lines():
        if line.startswith(">"):
            if name and name not in seqs:
                seqs[name] = "".join(buf)
            buf = []
            if key == "id":
                name = line[1:].split()[0]
            else:
                m = re.search(rf"{key}:(\S+)", line)
                name = m.group(1) if m else None
        else:
            buf.append(line.strip())
    if name and name not in seqs:
        seqs[name] = "".join(buf)
    return seqs


def build_ripr_pantranscriptome(cache_dir=None, models_dir=None, threads: int = 4) -> dict:
    """FASTA of the RIPR gene models (sequence names = RIPR_T_ids, in model order) from public sources."""
    root = cache_root(cache_dir) / "canola" / "ripr_pantranscriptome"
    root.mkdir(parents=True, exist_ok=True)
    out = root / "RIPR_pantranscriptome.fa"
    report = root / "RIPR_pantranscriptome.json"
    if out.exists() and report.exists():
        info = json.loads(report.read_text())
        return {"fasta": out, "name": info["name"], "gene_key": None, "check": info["check"], "missing": info["missing"]}
    from ..config import models_dir as _md
    base = Path(models_dir) if models_dir else _md()
    ids_path = base / "feature_ids/canola/RIPR_T_ids.txt"
    if not ids_path.exists():
        raise PrepareError(f"{ids_path} not found; set --models-dir or CROPMETACAST_MODELS.")
    ids = [l.strip() for l in open(ids_path) if l.strip()]
    seqs, checks = {}, {}
    for prefix, src in RIPR_SOURCES.items():
        dest = root / Path(src["url"]).name
        if not (dest.exists() and Path(str(dest) + ".ok").exists()):
            fetch(src["url"], dest)
        if src.get("sha256"):
            got = file_sha256(dest)
            if got != src["sha256"]:
                dest.unlink(missing_ok=True)
                raise PrepareError(f"{dest.name} changed on the server (SHA-256 {got[:12]}..., expected {src['sha256'][:12]}...); "
                                   "the RIPR markers may no longer match it. Give the pan-transcriptome with --transcripts.")
            checks[prefix] = "SHA-256 ok"
        else:
            checks[prefix] = _verify_ensembl(dest, src.get("checksums"))
        part = _read_fasta_by(dest, src["key"])
        seqs.update({k: v for k, v in part.items() if k.startswith(prefix) and k not in seqs})
    missing = [t for t in ids if t not in seqs]
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        for t in ids:
            s = seqs.get(t)
            if s:
                fh.write(f">{t}\n" + "\n".join(s[i:i + 60] for i in range(0, len(s), 60)) + "\n")
    os.replace(tmp, out)
    run([tool_path("samtools"), "faidx", str(out)])
    sha = file_sha256(out)
    if sha != RIPR_PANTRANSCRIPTOME_SHA256:
        log.warning("the rebuilt RIPR pan-transcriptome differs from the tested build (SHA-256 %s...)", sha[:12])
    info = {"sha256": sha, "sha256_tested": sha == RIPR_PANTRANSCRIPTOME_SHA256, "name": "RIPR pan-transcriptome rebuilt from Ensembl Plants 63 (Bna, Bo CDS) and York Brapa_cds (Cab)",
            "check": checks, "models": len(ids), "present": len(ids) - len(missing), "missing": len(missing),
            "missing_examples": missing[:10]}
    report.write_text(json.dumps(info, indent=1))
    log.info("RIPR pan-transcriptome: %d of %d gene models (%d missing from the public sources)",
             len(ids) - len(missing), len(ids), len(missing))
    return {"fasta": out, "name": info["name"], "gene_key": None, "check": checks, "missing": len(missing)}
