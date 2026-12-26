"""cropmetacast.prepare input handling, downloads (local HTTP server) and site/liftover helpers (no network)."""
import gzip
import hashlib
import http.server
import json
import os
import threading
from functools import partial
from pathlib import Path

import pandas as pd
import pytest

from cropmetacast.prepare import catalog
from cropmetacast.prepare._util import PrepareError
from cropmetacast.prepare.download import download_run, fetch, is_accession, is_run_accession
from cropmetacast.prepare.inputs import parse_inputs
from cropmetacast.prepare.sites import Chain, load_site_file


def _fq(path, n, prefix="r", mate=1):
    with gzip.open(path, "wt") as fh:
        for i in range(n):
            fh.write(f"@{prefix}{i}/{mate}\nACGTACGTAC\n+\nIIIIIIIIII\n")


def test_directory_pairs_and_types(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    _fq(d / "S1_R1_001.fastq.gz", 2)
    _fq(d / "S1_R2_001.fastq.gz", 2, mate=2)
    _fq(d / "S2_1.fq.gz", 2)
    _fq(d / "S2_2.fq.gz", 2, mate=2)
    _fq(d / "S3.fastq.gz", 2)
    (d / "S4.bam").write_bytes(b"BAM")
    parsed = parse_inputs(str(d))
    got = {s.name: (sorted(s.kinds), [len(u.files) for u in s.units]) for s in parsed.samples}
    assert got == {"S1": (["fastq"], [2]), "S2": (["fastq"], [2]), "S3": (["fastq"], [1]), "S4": (["bam"], [1])}


def test_sheet_and_accessions(tmp_path):
    _fq(tmp_path / "a_1.fq.gz", 1)
    _fq(tmp_path / "a_2.fq.gz", 1, mate=2)
    sheet = tmp_path / "s.tsv"
    sheet.write_text("sample\tr1\tr2\nlineX\ta_1.fq.gz\ta_2.fq.gz\nlineY\tSRR1239605\n")
    parsed = parse_inputs(str(sheet))
    assert [s.name for s in parsed.samples] == ["lineX", "lineY"]
    assert parsed.samples[1].units[0].accession == "SRR1239605"
    parsed = parse_inputs("SRR1239605, ERR000001")
    assert [s.name for s in parsed.samples] == ["SRR1239605", "ERR000001"]
    lst = tmp_path / "runs.txt"
    lst.write_text("SRR1239605\nSRR1239606\n")
    assert [s.name for s in parse_inputs(str(lst)).samples] == ["SRR1239605", "SRR1239606"]
    assert is_run_accession("DRR123456") and is_accession("PRJNA171289") and not is_accession("C001")


def test_passthrough_and_errors(tmp_path):
    v = tmp_path / "g.vcf.gz"
    v.write_bytes(b"x")
    assert parse_inputs(str(v)).passthrough == v
    m = tmp_path / "tpm.csv"
    m.write_text("gene,s1\ng1,0.5\n")
    assert parse_inputs(str(m), "expression").passthrough == m
    with pytest.raises(PrepareError):
        parse_inputs(str(tmp_path / "missing.fastq.gz"))


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        rng = self.headers.get("Range")
        if rng:
            a, b = rng.split("=")[1].split("-")
            a = int(a)
            b = int(b) if b else len(data) - 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            body = data[a:b + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        path = Path(self.translate_path(self.path))
        self.send_response(200)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(_RangeHandler, directory=str(root)))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    old = {k: os.environ.pop(k, None) for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY")}
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    for k, v in old.items():
        if v is not None:
            os.environ[k] = v


def test_resumable_download_with_md5(server, tmp_path):
    root, base = server
    data = os.urandom(3 << 20)
    (root / "f.bin").write_bytes(data)
    md5 = hashlib.md5(data).hexdigest()
    dest = tmp_path / "dl" / "f.bin"
    dest.parent.mkdir()
    (dest.parent / "f.bin.part0").write_bytes(data[:1000])   # an interrupted earlier transfer
    fetch(f"{base}/f.bin", dest, md5=md5, connections=3)
    assert dest.read_bytes() == data
    with pytest.raises(PrepareError):
        fetch(f"{base}/f.bin", tmp_path / "dl" / "g.bin", md5="0" * 32, connections=2)


def test_partial_run_download_keeps_first_reads(server, tmp_path):
    root, base = server
    _fq(root / "X_1.fastq.gz", 5000, "x", 1)
    _fq(root / "X_2.fastq.gz", 5000, "x", 2)
    row = {"run_accession": "SRR0000001", "read_count": 5000,
           "fastq_ftp": [f"{base}/X_1.fastq.gz", f"{base}/X_2.fastq.gz"],
           "fastq_md5": ["", ""], "fastq_bytes": [(root / "X_1.fastq.gz").stat().st_size, (root / "X_2.fastq.gz").stat().st_size]}
    files = download_run(row, tmp_path / "reads", max_reads=1234, connections=2)
    assert len(files) == 2
    for f in files:
        with gzip.open(f, "rt") as fh:
            assert sum(1 for _ in fh) == 4 * 1234
    full = download_run(row, tmp_path / "reads_full", connections=2)
    with gzip.open(full[1], "rt") as fh:
        assert sum(1 for _ in fh) == 4 * 5000


def test_chain_liftover_both_strands(tmp_path):
    chain = tmp_path / "c.chain"
    # target 1:0-1000 -> query 1:100-1100 (+); target 1:2000-2100 -> query 2 reverse strand (size 5000) 0-100
    chain.write_text("chain 1 1 5000 + 0 1000 1 5000 + 100 1100 1\n1000\n\n"
                     "chain 1 1 5000 + 2000 2100 2 5000 - 0 100 2\n100\n\n")
    c = Chain(chain)
    assert c.lift("1", 1) == ("1", 101, "+")
    assert c.lift("1", 2001) == ("2", 5000, "-")
    assert c.lift("1", 1500) is None


def test_site_table_and_catalog(tmp_path):
    t = tmp_path / "s.tsv"
    t.write_text("chr01\t100\tA\tG\nchr02\t5\tC\tT\n")
    df = load_site_file(str(t))
    assert list(df["pos"]) == [100, 5] and list(df["alt"]) == ["G", "T"]
    assert catalog.default_marker_set("rice") == "HZAU"
    assert catalog.default_marker_set("canola", "RIPR_leaf") == "RIPR"
    assert catalog.MARKER_SETS["IPK"]["from_reads"] is False


def test_register_cli_dry_run(tmp_path, capsys):
    import argparse
    from cropmetacast.prepare import register_cli
    _fq(tmp_path / "L1_R1.fastq.gz", 2)
    _fq(tmp_path / "L1_R2.fastq.gz", 2, mate=2)
    parser = argparse.ArgumentParser(prog="cropmetacast")
    sub = parser.add_subparsers(dest="command", required=True)
    register_cli(sub)
    args = parser.parse_args(["prepare", "--species", "rice", "--genotype-input", str(tmp_path),
                              "--out", str(tmp_path / "o"), "--dry-run"])
    assert args._handler(args) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]["genotype"]["samples"]
    assert plan[0]["sample"] == "L1" and plan[0]["kind"] == ["fastq"]


def test_model_site_table_is_recognised(tmp_path):
    from cropmetacast.prepare.genotype import _resolve_sites
    t = tmp_path / "model_sites_canola.csv"
    rows = "\n".join(f"Bna{i},{i + 1},Bna{i}:{i + 1}:A,A,,RIPR gene models,RIPR" for i in range(catalog.MARKER_SETS["RIPR"]["n"]))
    t.write_text("chrom,pos,id,ref,alt,assembly,population\n" + rows + "\n")
    assert _resolve_sites("canola", str(t), None, None) == ("RIPR", None, "transcript")
    small = tmp_path / "mine.csv"
    small.write_text("chrom,pos,id,ref,alt,assembly,population\nchr01,100,s1,A,G,IRGSP-1.0,mine\n")
    name, df, kind = _resolve_sites("rice", str(small), None, None)
    assert name == "custom" and kind == "genome" and list(df["id"]) == ["s1"]
