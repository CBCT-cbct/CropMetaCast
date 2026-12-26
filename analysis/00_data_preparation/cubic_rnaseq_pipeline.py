"""Stream-subsample CUBIC leaf RNA-seq (first N read pairs per library) and quantify with kallisto.

Usage: python cubic_rnaseq_pipeline.py ROOT TARGETS_TSV N_PAIRS N_DOWNLOAD N_QUANT KALLISTO_EXE INDEX [QUANT_THREADS]

* For each line, both mates are streamed over HTTP, decompressed on the fly and the first
  N_PAIRS records of each mate are re-written as gzip (level 1). FASTQ order follows flow-cell
  position, so the first N records are a position-ordered, transcript-random subsample.
* Pairing is checked (equal record counts; identical first and last read names).
* kallisto quant (paired-end, defaults) runs as soon as the index exists; FASTQ is deleted after
  a successful quantification. Everything is resumable: lines with quant/<line>/DONE.json are
  skipped; partial downloads without a .ready.json marker are discarded on restart.
* Create the file ROOT/STOP to stop gracefully.
"""
import gzip
import json
import os
import random
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

ROOT, TARGETS = sys.argv[1], sys.argv[2]
N_PAIRS, N_DL, N_Q = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
KAL, IDX = sys.argv[6], sys.argv[7]
QT = int(sys.argv[8]) if len(sys.argv) > 8 else 3
TMP, QD, LOGD = (os.path.join(ROOT, d) for d in ("fastq_tmp", "quant", "logs"))
STOP = os.path.join(ROOT, "STOP")
for d in (TMP, QD, LOGD):
    os.makedirs(d, exist_ok=True)

lock = threading.Lock()
state = {"bytes": 0, "dl_finished": False, "in_quant": set(), "failed_dl": set(), "failed_q": set()}
rate_hist = []


def log(msg):
    with lock:
        with open(os.path.join(LOGD, "pipeline.log"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def is_done(line):
    return os.path.exists(os.path.join(QD, line, "DONE.json"))


def is_ready(line):
    """Downloaded pair waiting for (or under) quantification by any worker."""
    return any(os.path.exists(os.path.join(TMP, line + ext)) for ext in (".ready.json", ".sbxclaim.json"))


def read_name(header):
    name = header.split()[0].decode(errors="replace")
    return name[:-2] if name.endswith(("/1", "/2")) else name


def first_last_names(path):
    """Return (first read name, last read name, n_lines) by streaming the gzip file."""
    first, tail, n = None, b"", 0
    with gzip.open(path, "rb") as fh:
        while True:
            buf = fh.read(1 << 26)
            if not buf:
                break
            if first is None:
                first = read_name(buf.split(b"\n", 1)[0])
            n += buf.count(b"\n")
            tail = (tail + buf)[-4096:]
    lines = tail.rstrip(b"\n").split(b"\n")
    return first, read_name(lines[-4]), n


class StopRequested(Exception):
    pass


def fetch_mate(url, out_path, n_lines, max_reconnects=80):
    """Stream one mate; on dropped connections resume with an HTTP Range request from the
    last received byte, feeding the same decompressor (no data are re-downloaded)."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    written, nbytes, total, reconnects = 0, 0, None, 0

    def emit(data, out):
        nonlocal written
        nl = data.count(b"\n")
        if written + nl < n_lines:
            out.write(data)
            written += nl
            return False
        pos = -1
        for _ in range(n_lines - written):
            pos = data.index(b"\n", pos + 1)
        out.write(data[:pos + 1])
        written = n_lines
        return True

    with gzip.open(out_path, "wb", compresslevel=1) as out:
        while True:
            headers = {"Range": f"bytes={nbytes}-"} if nbytes else {}
            try:
                with requests.get(url, stream=True, timeout=(30, 90), headers=headers) as r:
                    if nbytes and r.status_code != 206:
                        raise RuntimeError(f"range request not honoured (HTTP {r.status_code})")
                    r.raise_for_status()
                    if total is None:
                        cr = r.headers.get("Content-Range")
                        total = int(cr.split("/")[-1]) if cr else int(r.headers.get("Content-Length", 0)) or None
                    for chunk in r.iter_content(1 << 20):
                        if os.path.exists(STOP):
                            raise StopRequested()
                        nbytes += len(chunk)
                        with lock:
                            state["bytes"] += len(chunk)
                        data = d.decompress(chunk)
                        while d.eof and d.unused_data:  # multi-member gzip
                            rest = d.unused_data
                            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                            data += d.decompress(rest)
                        if emit(data, out):
                            return written, nbytes, False, reconnects
                if total is not None and nbytes < total:
                    raise ConnectionError(f"stream ended early at {nbytes}/{total}")
                data = d.flush()
                if data and not data.endswith(b"\n"):
                    data += b"\n"
                emit(data, out)
                return written, nbytes, True, reconnects
            except (StopRequested, zlib.error):
                raise
            except Exception:  # noqa: BLE001 - dropped connection / timeout: resume
                reconnects += 1
                if reconnects > max_reconnects:
                    raise
                time.sleep(min(60, 3 * reconnects))


def process_line(row):
    line = row.line
    if is_done(line) or is_ready(line) or os.path.exists(os.path.join(TMP, line + ".failed.json")):
        return True
    f1, f2 = (os.path.join(TMP, f"{line}_{k}.fq.gz") for k in (1, 2))
    n_lines = 4 * N_PAIRS
    is_ena = str(row.source).upper() == "ENA"
    max_attempts, max_rc = (3, 20) if is_ena else (7, 80)
    for attempt in range(1, max_attempts + 1):
        if os.path.exists(STOP):
            return False
        t0, res = time.time(), {}

        def run(key, url, path):
            try:
                res[key] = fetch_mate(url, path, n_lines, max_reconnects=max_rc)
            except Exception as e:  # noqa: BLE001
                res[key + "_err"] = repr(e)

        th = [threading.Thread(target=run, args=("r1", row.url_r1, f1)),
              threading.Thread(target=run, args=("r2", row.url_r2, f2))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        try:
            if "r1" not in res or "r2" not in res:
                raise RuntimeError(f"mate error: {res.get('r1_err')} | {res.get('r2_err')}")
            (w1, b1, e1, c1), (w2, b2, e2, c2) = res["r1"], res["r2"]
            if w1 != w2 or w1 % 4 or w1 == 0:
                raise RuntimeError(f"line-count mismatch r1={w1} r2={w2}")
            a1, z1, n1 = first_last_names(f1)
            a2, z2, n2 = first_last_names(f2)
            if (a1, z1, n1) != (a2, z2, n2):
                raise RuntimeError(f"pairing check failed {a1}/{a2} {z1}/{z2} {n1}/{n2}")
            info = {"line": line, "run": row.run_accession, "source": row.source, "pairs": w1 // 4,
                    "bytes_r1": b1, "bytes_r2": b2, "eof_r1": e1, "eof_r2": e2, "reconnects": c1 + c2,
                    "first_read": a1, "last_read": z1, "seconds": round(time.time() - t0, 1),
                    "attempt": attempt}
            with open(os.path.join(TMP, line + ".ready.json"), "w") as fh:
                json.dump(info, fh)
            log(f"READY {line} pairs={w1 // 4} MB={(b1 + b2) / 1e6:.0f} s={info['seconds']}")
            return True
        except Exception as e:  # noqa: BLE001
            log(f"RETRY {line} attempt={attempt} err={e!r}"[:600])
            for p in (f1, f2):
                try:
                    os.remove(p)
                except OSError:
                    pass
            time.sleep(min(600, 30 * attempt))
    with lock:
        state["failed_dl"].add(line)
    log(f"FAILED_DOWNLOAD {line}")
    return False


def quant_one(line):
    f1, f2 = (os.path.join(TMP, f"{line}_{k}.fq.gz") for k in (1, 2))
    out = os.path.join(QD, line)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    p = subprocess.run([KAL, "quant", "-i", IDX, "-o", out, "-t", str(QT), f1, f2],
                       capture_output=True, text=True)
    with open(os.path.join(out, "kallisto.log"), "w", encoding="utf-8") as fh:
        fh.write(p.stdout + "\n" + p.stderr)
    ok = p.returncode == 0 and os.path.exists(os.path.join(out, "abundance.tsv"))
    if ok:
        ri = json.load(open(os.path.join(out, "run_info.json")))
        meta = json.load(open(os.path.join(TMP, line + ".ready.json")))
        meta.update({k: ri.get(k) for k in ("n_processed", "n_pseudoaligned", "p_pseudoaligned",
                                            "n_unique", "kallisto_version", "index_version")})
        meta["quant_seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(out, "DONE.json"), "w") as fh:
            json.dump(meta, fh)
        for pth in (f1, f2, os.path.join(TMP, line + ".ready.json")):
            try:
                os.remove(pth)
            except OSError:
                pass
        log(f"QUANT_OK {line} processed={ri.get('n_processed')} p_aligned={ri.get('p_pseudoaligned')}")
    else:
        with lock:
            state["failed_q"].add(line)
        log(f"QUANT_FAIL {line} rc={p.returncode} {p.stderr[-300:]!r}")


def quant_worker():
    while True:
        if os.path.exists(STOP):
            return
        if not os.path.exists(IDX):
            time.sleep(30)
            continue
        pick = None
        with lock:
            for f in sorted(os.listdir(TMP)):
                if f.endswith(".ready.json"):
                    ln = f[:-11]
                    if ln not in state["in_quant"] and ln not in state["failed_q"] and not is_done(ln):
                        pick = ln
                        state["in_quant"].add(ln)
                        break
        if pick is None:
            if state["dl_finished"]:
                return
            time.sleep(20)
            continue
        try:
            quant_one(pick)
        finally:
            with lock:
                state["in_quant"].discard(pick)


def status_worker(total):
    while True:
        with lock:
            b = state["bytes"]
        rate_hist.append((time.time(), b))
        while len(rate_hist) > 2 and rate_hist[0][0] < time.time() - 900:
            rate_hist.pop(0)
        (t0, b0), (t1, b1) = rate_hist[0], rate_hist[-1]
        mbps = (b1 - b0) / 1e6 / max(t1 - t0, 1)
        n_done = sum(is_done(ln) for ln in total)
        n_ready = sum(1 for f in os.listdir(TMP) if f.endswith(".ready.json"))
        st = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "lines_total": len(total), "quantified": n_done,
              "ready_waiting_quant": n_ready, "failed_download": sorted(state["failed_dl"]),
              "failed_quant": sorted(state["failed_q"]), "MB_downloaded_this_session": round(b / 1e6, 1),
              "MBps_last15min": round(mbps, 2), "index_present": os.path.exists(IDX),
              "download_finished": state["dl_finished"]}
        with open(os.path.join(LOGD, "status.json"), "w") as fh:
            json.dump(st, fh, indent=1)
        if state["dl_finished"] and not state["in_quant"] and n_ready == 0:
            return
        if os.path.exists(STOP):
            return
        time.sleep(60)


def main():
    tg = pd.read_csv(TARGETS, sep="\t")
    for f in os.listdir(TMP):  # discard partial downloads from interrupted sessions
        ln_ = f.rsplit("_", 1)[0]
        if f.endswith(".fq.gz") and not is_ready(ln_) and not os.path.exists(os.path.join(TMP, ln_ + ".failed.json")):
            try:
                os.remove(os.path.join(TMP, f))
            except OSError as e:
                log(f"could not remove partial file {f}: {e!r}")
    rows = list(tg.itertuples(index=False))
    random.Random(20261008).shuffle(rows)  # random processing order -> early subsets are random
    todo = [r for r in rows if not is_done(r.line) and not is_ready(r.line)
            and not os.path.exists(os.path.join(TMP, r.line + ".failed.json"))]
    todo = [r for r in todo if str(r.source).upper() != "ENA"] + [r for r in todo if str(r.source).upper() == "ENA"]
    log(f"START pid={os.getpid()} todo={len(todo)} of {len(rows)} N_PAIRS={N_PAIRS} N_DL={N_DL} N_Q={N_Q}")
    threading.Thread(target=status_worker, args=([r.line for r in rows],), daemon=True).start()
    qs = [threading.Thread(target=quant_worker) for _ in range(N_Q)]
    for q in qs:
        q.start()
    with ThreadPoolExecutor(N_DL) as ex:
        list(ex.map(process_line, todo))
    state["dl_finished"] = True
    log("DOWNLOADS_FINISHED")
    for q in qs:
        q.join()
    time.sleep(65)
    log("ALL_FINISHED")


if __name__ == "__main__":
    main()
