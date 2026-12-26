"""Downloads: ENA/SRA run lookup, resumable multi-connection HTTPS transfers with md5 checks, and sra-tools.

Reads are taken from the ENA FASTQ mirror first (the filereport API gives the fastq_ftp links and their md5),
then from NCBI with prefetch + fasterq-dump. A partial download (--max-reads) fetches only the first part of each
FASTQ file and keeps exactly the requested number of reads or read pairs.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ._util import PrepareError, file_md5, log, run, tool_path

RUN_RE = re.compile(r"^(SRR|ERR|DRR|CRR)\d{5,}$", re.I)
EXPANDABLE_RE = re.compile(r"^(SRX|ERX|DRX|SRS|ERS|DRS|SAMN|SAMEA|SAMD|SRP|ERP|DRP|PRJNA|PRJEB|PRJDB)\d+$", re.I)
ENA_PORTAL = "https://www.ebi.ac.uk/ena/portal/api/filereport"
ENA_FIELDS = ("run_accession,sample_accession,sample_alias,sample_title,library_layout,library_strategy,"
              "library_source,instrument_platform,read_count,base_count,fastq_ftp,fastq_md5,fastq_bytes,"
              "scientific_name")
USER_AGENT = "cropmetacast-prepare/1.2"
CHUNK = 1 << 20


def is_run_accession(text: str) -> bool:
    return bool(RUN_RE.match(str(text).strip()))


def is_accession(text: str) -> bool:
    text = str(text).strip()
    return bool(RUN_RE.match(text) or EXPANDABLE_RE.match(text))


def _request(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def http_get_text(url, timeout=60, retries=4) -> str:
    last = None
    for attempt in range(retries):
        try:
            with _request(url, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise PrepareError(f"Could not read {url}: {last}")


def ena_runs(accession: str, cache_dir: Path | None = None) -> list[dict]:
    """Runs of an accession (run, experiment, sample, study or project) from the ENA filereport API."""
    accession = str(accession).strip()
    cache = Path(cache_dir) / "ena" / f"{accession}.json" if cache_dir else None
    if cache and cache.exists():
        return json.loads(cache.read_text())
    query = urllib.parse.urlencode({"accession": accession, "result": "read_run", "fields": ENA_FIELDS,
                                    "format": "tsv", "limit": 0})
    text = http_get_text(f"{ENA_PORTAL}?{query}")
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 2:
        raise PrepareError(f"ENA has no read runs for {accession}.")
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        vals = line.split("\t") + [""] * len(header)
        row = dict(zip(header, vals))
        for key in ("fastq_ftp", "fastq_md5", "fastq_bytes"):
            row[key] = [x for x in row.get(key, "").split(";") if x]
        row["fastq_bytes"] = [int(x) for x in row["fastq_bytes"]]
        for key in ("read_count", "base_count"):
            row[key] = int(row[key]) if row.get(key, "").isdigit() else None
        rows.append(row)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, indent=1))
    return rows


def _pick_fastq(row: dict):
    """(urls, md5s, bytes) of the read files: the _1/_2 pair for paired runs, else the single file."""
    urls, md5s, sizes = row["fastq_ftp"], row["fastq_md5"], row["fastq_bytes"]
    entries = list(zip(urls, md5s or [""] * len(urls), sizes or [0] * len(urls)))
    paired = [e for e in entries if re.search(r"_[12]\.f(ast)?q\.gz$", e[0])]
    chosen = sorted(paired, key=lambda e: e[0]) if len(paired) == 2 else entries[:1]
    return ([("https://" + u if not u.startswith(("http", "ftp://")) else u) for u, _, _ in chosen],
            [m for _, m, _ in chosen], [s for _, _, s in chosen])


def _remote_size(url) -> tuple[int | None, bool]:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            size = resp.headers.get("Content-Length")
            ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
            return (int(size) if size else None), ranges
    except Exception:
        return None, False


def _html_part(part: Path) -> bool:
    """A part file that holds a web page (an error or directory page of the server) instead of data."""
    try:
        with open(part, "rb") as fh:
            head = fh.read(64).lstrip().lower()
    except OSError:
        return False
    return head.startswith((b"<!doctype html", b"<html"))


def _fetch_range(url, part: Path, start: int, end: int | None, errors: list, retries=30):
    """Append bytes [start + len(part), end] of url to part, resuming after interruptions. A response that is a web
    page (for example an error or directory page sent instead of the file) is never written to the part file."""
    if start == 0 and part.exists() and _html_part(part):
        part.unlink()                       # left by an earlier run: start this part again
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if end is not None and start + have > end:
            return
        headers = {"Range": f"bytes={start + have}-{'' if end is None else end}"}
        try:
            with _request(url, headers=headers, timeout=120) as resp:
                if "text/html" in (resp.headers.get("Content-Type") or "").lower():
                    raise PrepareError(f"the server sent a web page instead of the file {url} (the archive may be "
                                       "rearranging it); run the same command again later, or fetch the reads from NCBI with "
                                       "cropmetacast prepare ... --download sra")
                if resp.status == 200 and start + have > 0:
                    raise PrepareError("server ignored the byte range")
                out = open(part, "ab")
                with out:
                    while True:
                        block = resp.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
            if end is None or part.stat().st_size >= end - start + 1:
                return
        except PrepareError as exc:
            errors.append(str(exc))
            return
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 416):       # not there, or shorter than the archive's listing says: retrying cannot help
                errors.append(f"HTTP {exc.code} for {url}: the archive does not serve this file as listed; run the same "
                              "command again later, or fetch the reads from NCBI with cropmetacast prepare ... --download sra")
                return
            log.debug("retry %s (%s)", part.name, exc)
            time.sleep(min(60, 2 ** min(attempt, 5)))
        except Exception as exc:  # network hiccup: retry from the current size
            log.debug("retry %s (%s)", part.name, exc)
            time.sleep(min(60, 2 ** min(attempt, 5)))
    errors.append(f"gave up after {retries} attempts: {url}")


def fetch(url: str, dest: Path, md5: str | None = None, size: int | None = None, connections: int = 4,
          max_bytes: int | None = None) -> Path:
    """Download url to dest with resume and parallel byte ranges; verify md5 for complete files.

    max_bytes fetches only the first max_bytes bytes (dest is then a prefix of the remote file).
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok = dest.with_name(dest.name + ".ok")
    if dest.exists() and ok.exists():
        info = json.loads(ok.read_text())  # finished earlier
        if info.get("max_bytes") == max_bytes or (max_bytes and info.get("bytes", 0) >= max_bytes):
            return dest
    if size is None:
        size, _ = _remote_size(url)
    total = min(size, max_bytes) if (size and max_bytes) else (max_bytes or size)
    nconn = max(1, int(connections)) if total and total > 32 * CHUNK else 1
    seg = math.ceil(total / nconn) if total else None
    parts, threads, errors = [], [], []
    t0 = time.time()
    resumed = sum(dest.with_name(f"{dest.name}.part{i}").stat().st_size for i in range(nconn)
                  if dest.with_name(f"{dest.name}.part{i}").exists())
    for i in range(nconn):
        part = dest.with_name(f"{dest.name}.part{i}")
        start = i * seg if seg else 0
        end = min(total, (i + 1) * seg) - 1 if seg else None
        parts.append(part)
        th = threading.Thread(target=_fetch_range, args=(url, part, start, end, errors), daemon=True)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    if errors:
        raise PrepareError(f"Download of {url} failed: {errors[0]}")
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as out:
        for i, part in enumerate(parts):
            want = (min(total, (i + 1) * seg) - i * seg) if seg else None
            got = part.stat().st_size
            if want is not None and got < want:
                raise PrepareError(f"Download of {url} is incomplete ({got} of {want} bytes in part {i}); re-run to resume.")
            with open(part, "rb") as fh:
                if want is not None and got > want:
                    out.write(fh.read(want))
                else:
                    shutil.copyfileobj(fh, out, 16 << 20)
    nbytes = tmp.stat().st_size
    verified = None
    if md5 and not max_bytes:
        got = file_md5(tmp)
        if got != md5:
            for p in parts:
                p.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
            raise PrepareError(f"md5 mismatch for {url} (expected {md5}, got {got}); partial files removed, re-run to download again.")
        verified = "md5"
    os.replace(tmp, dest)
    for p in parts:
        p.unlink(missing_ok=True)
    rate = max(0, nbytes - resumed) / max(1e-6, time.time() - t0)
    ok.write_text(json.dumps({"url": url, "bytes": nbytes, "md5": md5, "verified": verified, "max_bytes": max_bytes}))
    log.info("downloaded %s (%.1f MB%s, %.1f MB/s%s)", dest.name, nbytes / 1e6,
             f", {resumed / 1e6:.1f} MB resumed" if resumed else "", rate / 1e6,
             ", md5 ok" if verified else (", first part of the file" if max_bytes else ""))
    return dest


def _write_first_reads(src_gz: Path, dest: Path, n_reads: int, threads: int = 2) -> int:
    """Copy the first n_reads FASTQ records of a (possibly truncated) gzip file to a bgzip/gzip file."""
    count = 0
    tmp = dest.with_name(dest.name + ".tmp")
    bgzip = tool_path("bgzip", required=False)
    import subprocess
    if bgzip:
        out_fh = open(tmp, "wb")
        proc = subprocess.Popen([bgzip, "-@", str(max(1, threads)), "-l", "4", "-c"], stdin=subprocess.PIPE, stdout=out_fh)
        sink = proc.stdin
    else:
        proc, out_fh = None, None
        sink = gzip.open(tmp, "wb", compresslevel=4)
    try:
        with gzip.open(src_gz, "rb") as fh:
            buf = []
            try:
                for line in fh:
                    buf.append(line)
                    if len(buf) == 4:
                        if not buf[0].startswith(b"@") or not buf[2].startswith(b"+") or len(buf[1]) != len(buf[3]):
                            raise PrepareError(f"{src_gz.name} is not a FASTQ file (record {count + 1}).")
                        sink.write(b"".join(buf))
                        buf = []
                        count += 1
                        if count >= n_reads:
                            break
            except (EOFError, OSError, gzip.BadGzipFile):
                pass  # the prefix ends inside a gzip block: keep the complete records read so far
    finally:
        sink.close()
        if proc:
            proc.wait()
            out_fh.close()
    os.replace(tmp, dest)
    return count


def download_run(row: dict, dest_dir: Path, max_reads: int | None = None, connections: int = 4,
                 method: str = "auto", threads: int = 2) -> list[Path]:
    """Local FASTQ files (1 or 2) of one run, downloaded once and cached under dest_dir."""
    run_acc = row["run_accession"]
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tag = f".first{max_reads}" if max_reads else ""
    if method in ("auto", "ena") and row.get("fastq_ftp"):
        urls, md5s, sizes = _pick_fastq(row)
        if max_reads and row.get("read_count") and max_reads >= row["read_count"]:
            max_reads = None
            tag = ""
        out = []
        for i, (url, md5, size) in enumerate(zip(urls, md5s, sizes)):
            name = Path(urllib.parse.urlparse(url).path).name
            if not max_reads:
                out.append(fetch(url, dest_dir / name, md5=md5 or None, size=size or None, connections=connections))
                continue
            final = dest_dir / name.replace(".fastq.gz", f"{tag}.fastq.gz").replace(".fq.gz", f"{tag}.fq.gz")
            done = final.with_name(final.name + ".ok")
            if final.exists() and done.exists():
                out.append(final)
                continue
            frac = min(1.0, max_reads / row["read_count"]) if row.get("read_count") else 0.1
            want = int(size * frac * 1.06) + (4 << 20) if size else int(max_reads * 250)
            while True:
                prefix = fetch(url, dest_dir / (name + ".prefix"), size=size or None, connections=connections,
                               max_bytes=min(want, size) if size else want)
                got = _write_first_reads(prefix, final, max_reads, threads)
                if got >= max_reads or (size and want >= size):
                    break
                want = int(want * 1.25) + (8 << 20)
                log.info("prefix of %s held %d reads; fetching more", name, got)
            prefix.unlink(missing_ok=True)
            prefix.with_name(prefix.name + ".ok").unlink(missing_ok=True)
            done.write_text(json.dumps({"url": url, "reads": got, "partial": True,
                                        "note": "first reads of the remote file; md5 refers to the full file and was not checked"}))
            out.append(final)
        return out
    if method in ("auto", "sra"):
        return sra_download(run_acc, dest_dir, max_reads=max_reads, threads=threads)
    raise PrepareError(f"No FASTQ files of {run_acc} are available from ENA; use --download sra.")


def sra_download(run_acc: str, dest_dir: Path, max_reads: int | None = None, threads: int = 2) -> list[Path]:
    """prefetch + fasterq-dump (fastq-dump -X for a partial run); outputs gzip FASTQ files."""
    dest_dir = Path(dest_dir)
    done = dest_dir / f"{run_acc}.sra.ok"
    if done.exists():
        return [Path(p) for p in json.loads(done.read_text())["files"]]
    work = dest_dir / f"{run_acc}_sra"
    work.mkdir(parents=True, exist_ok=True)
    if max_reads:
        fqd = tool_path("fastq-dump", required=False) or tool_path("fasterq-dump")
        run([fqd, "-X", str(max_reads), "--split-files", "--skip-technical", "-O", str(work), run_acc])
    else:
        run([tool_path("prefetch"), run_acc, "-O", str(work), "--max-size", "u"])
        sra = next(work.rglob(f"{run_acc}.sra*"), None)
        run([tool_path("fasterq-dump"), "--split-3", "--skip-technical", "-e", str(max(1, threads)),
             "-O", str(work), str(sra or run_acc)])
    files = sorted(work.glob(f"{run_acc}*.fastq"))
    if not files:
        raise PrepareError(f"sra-tools produced no FASTQ for {run_acc}.")
    pairs = [f for f in files if re.search(r"_[12]\.fastq$", f.name)]
    files = pairs if len(pairs) == 2 else files[:1]
    bgzip = tool_path("bgzip")
    out = []
    for f in files:
        run([bgzip, "-f", "-@", str(max(1, threads)), str(f)])
        target = dest_dir / (f.name + ".gz")
        os.replace(str(f) + ".gz", target)
        out.append(target)
    shutil.rmtree(work, ignore_errors=True)
    done.write_text(json.dumps({"files": [str(p) for p in out], "max_reads": max_reads}))
    return out
