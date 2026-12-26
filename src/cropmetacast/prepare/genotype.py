"""Raw sequence data -> genotypes at the model marker sites (VCF), with per-sample quality control.

FASTQ (or run accessions, downloaded from ENA/SRA) are aligned with minimap2 -x sr (default) or bwa-mem2;
BAM/CRAM files are used as they are; genome assemblies are aligned with minimap2 -x asm5. Genotypes are called only
at the requested sites: bcftools mpileup -T sites -a AD,DP | bcftools call -m -C alleles -T sites.
"""
from __future__ import annotations

import bisect
import gzip
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import catalog
from ._util import PrepareError, Step, check_space, log, run, setup_logging, tool_path, tool_report
from .download import download_run, ena_runs
from .inputs import Parsed, Sample, parse_inputs
from .references import (bwa_mem2_index, cache_root, ensure_genome, ensure_transcripts, fasta_names,
                         minimap2_index)
from .sites import (attach_reference, lift_sites, load_marker_set, load_site_file, maize_chain_files,
                    write_bcftools_sites)

# Chromosome 1 lengths identify the maize assembly of a BAM header.
MAIZE_CHR1 = {301476924: "v3", 307041717: "v4", 308452471: "v5"}
VERSION = "1.0.0"


# ----------------------------------------------------------------------------------------------- reads
def _mate_name(header: bytes) -> bytes:
    token = header.split()[0] if header.split() else header
    return re.sub(rb"[/.:_][12]$", b"", token)


def _split_reads(files, out_dir: Path, chunk_reads: int, max_reads: int | None) -> list[tuple]:
    """Split FASTQ (1 or 2 files) into chunks of chunk_reads records (pairs); stop after max_reads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "split.done"
    if done.exists():
        info = json.loads(done.read_text())
        return [tuple(Path(p) for p in c) for c in info["chunks"]], info["reads"]
    for old in out_dir.glob("chunk*.fq.gz"):
        old.unlink()
    handles = [subprocess.Popen(["gzip", "-dc", str(f)], stdout=subprocess.PIPE, bufsize=1 << 20)
               if str(f).endswith(".gz") else subprocess.Popen(["cat", str(f)], stdout=subprocess.PIPE, bufsize=1 << 20)
               for f in files]
    streams = [h.stdout for h in handles]
    chunks, n, idx, writers = [], 0, 0, None
    bgzip = tool_path("bgzip")

    def open_chunk(i):
        paths = tuple(out_dir / f"chunk{i:04d}_{m + 1}.fq.gz" for m in range(len(streams)))
        procs = [subprocess.Popen([bgzip, "-l", "1", "-c"], stdin=subprocess.PIPE, stdout=open(p, "wb")) for p in paths]
        return paths, procs

    def close_chunk(w):
        for p in w[1]:
            p.stdin.close()
            p.wait()

    try:
        while True:
            recs = []
            for s in streams:
                rec = [s.readline() for _ in range(4)]
                recs.append(rec)
            if not recs[0][0]:
                break
            if any(not r[3] for r in recs):
                raise PrepareError("FASTQ files end early or are not in the same order (paired files must match).")
            if len(recs) == 2 and _mate_name(recs[0][0]) != _mate_name(recs[1][0]):
                raise PrepareError(f"Read names of the two mates differ ({recs[0][0][:40]!r} vs {recs[1][0][:40]!r}).")
            if writers is None or (chunk_reads and n and n % chunk_reads == 0):
                if writers:
                    close_chunk(writers)
                    chunks.append(writers[0])
                writers = open_chunk(idx)
                idx += 1
            for rec, proc in zip(recs, writers[1]):
                proc.stdin.write(b"".join(rec))
            n += 1
            if max_reads and n >= max_reads:
                break
    finally:
        for h in handles:
            h.stdout.close()
            h.kill()
            h.wait()
        if writers:
            close_chunk(writers)
            chunks.append(writers[0])
    done.write_text(json.dumps({"chunks": [[str(p) for p in c] for c in chunks], "reads": n}))
    return chunks, n


def _align_chunk(chunk, bam: Path, ref: dict, aligner: str, preset: str, rg: str, threads: int):
    log_file = bam.with_suffix(".log")
    sort_mem = "512M"
    reads = " ".join(str(c) for c in chunk)
    if aligner == "bwa-mem2":
        align = f"{tool_path('bwa-mem2')} mem -t {threads} -R '{rg}' {ref['bwa']} {reads}"
    else:
        align = f"{tool_path('minimap2')} -ax {preset} --secondary=no -t {threads} -R '{rg}' {ref['mmi']} {reads}"
    tmp = bam.with_suffix(".tmp.bam")
    run(f"{align} 2>>{log_file} | {tool_path('samtools')} sort -@ {max(1, threads // 2)} -m {sort_mem} "
        f"-T {bam.with_suffix('.sorttmp')} -o {tmp} - 2>>{log_file}")
    os.replace(tmp, bam)


def _reads_for_sample(sample: Sample, work: Path, opts: dict) -> list[tuple]:
    """Local FASTQ units (tuples of 1-2 files) of a sample, downloading accessions as needed."""
    units = []
    for u in sample.units:
        if u.kind == "fastq":
            units.append(tuple(Path(f) for f in u.files))
        elif u.kind == "accession":
            row = u.meta or None
            if not row or "fastq_ftp" not in row:
                rows = ena_runs(u.accession, opts.get("cache_dir_root"))
                row = rows[0] if rows else {"run_accession": u.accession, "fastq_ftp": []}
            files = download_run(row, work / "reads" / sample.name, max_reads=opts.get("max_reads"),
                                 connections=opts.get("connections", 4), method=opts.get("download", "auto"),
                                 threads=opts["threads"])
            units.append(tuple(files))
    return units


def align_sample(sample: Sample, ref: dict, work: Path, opts: dict, preset: str = "sr") -> tuple[Path, dict]:
    """Sorted, indexed BAM of one sample (all runs merged) and read counts."""
    bam = work / f"{sample.name}.bam"
    marker = work / f"{sample.name}.bam.done"
    params = {"aligner": opts["aligner"], "ref": str(ref["fasta"]), "units": [str(u) for u in sample.units],
              "max_reads": opts.get("max_reads"), "preset": preset}
    with Step(marker, params, [bam]) as st:
        if st.done:
            return bam, json.loads(marker.read_text()).get("params", {}).get("_stats", {})
        units = _reads_for_sample(sample, work, opts)
        chunk_bams, reads_total = [], 0
        rg = f"@RG\\tID:{sample.name}\\tSM:{sample.name}\\tPL:ILLUMINA"
        remaining = opts.get("max_reads")
        for ui, files in enumerate(units):
            split_dir = work / f"{sample.name}.u{ui}.chunks"
            chunks, nreads = _split_reads(files, split_dir, opts.get("chunk_reads") or 0, remaining)
            reads_total += nreads
            for ci, chunk in enumerate(chunks):
                cb = split_dir / f"chunk{ci:04d}.bam"
                cdone = Path(str(cb) + ".done")
                if not cdone.exists():
                    t0 = time.time()
                    _align_chunk(chunk, cb, ref, opts["aligner"], preset, rg, opts["threads"])
                    cdone.write_text("ok")
                    log.info("%s: aligned chunk %d/%d of unit %d (%.0f s)", sample.name, ci + 1, len(chunks), ui + 1,
                             time.time() - t0)
                chunk_bams.append(cb)
            if remaining:
                remaining -= nreads
                if remaining <= 0:
                    break
        tmp = bam.with_suffix(".tmp.bam")
        if len(chunk_bams) == 1:
            shutil.copyfile(chunk_bams[0], tmp)
        else:
            run([tool_path("samtools"), "merge", "-f", "-@", str(opts["threads"]), "-o", str(tmp)] + [str(b) for b in chunk_bams])
        os.replace(tmp, bam)
        run([tool_path("samtools"), "index", str(bam)])
        flag = subprocess.run([tool_path("samtools"), "flagstat", "-O", "json", str(bam)], capture_output=True, text=True)
        stats = {"reads_used": reads_total}
        try:
            fj = json.loads(flag.stdout)["QC-passed reads"]
            stats.update(alignments=fj.get("total"), mapped=fj.get("mapped"), mapped_pct=fj.get("mapped %"),
                         properly_paired_pct=fj.get("properly paired %"))
        except Exception:
            pass
        st.params["_stats"] = stats
        if not opts.get("keep_reads"):
            for ui in range(len(units)):
                shutil.rmtree(work / f"{sample.name}.u{ui}.chunks", ignore_errors=True)
            shutil.rmtree(work / "reads" / sample.name, ignore_errors=True)
        log.info("%s: %s reads used, %s%% mapped", sample.name, stats.get("reads_used"), stats.get("mapped_pct"))
    return bam, stats


def bam_assembly(bam: Path) -> dict:
    """Sequence names and lengths in a BAM/CRAM header."""
    res = subprocess.run([tool_path("samtools"), "view", "-H", str(bam)], capture_output=True, text=True)
    if res.returncode != 0:
        raise PrepareError(f"Cannot read the header of {bam}: {res.stderr[-300:]}")
    seqs = {}
    for line in res.stdout.splitlines():
        if line.startswith("@SQ"):
            f = dict(x.split(":", 1) for x in line.split("\t")[1:] if ":" in x)
            seqs[f.get("SN")] = int(f.get("LN", 0))
    return seqs


# ----------------------------------------------------------------------------------------------- calling
def call_sites(bams: list[Path], ref_fasta: Path, sites_file: Path, with_alleles: bool, out: Path, opts: dict):
    """bcftools mpileup -T sites -a AD,DP | bcftools call -m [-C alleles] -T sites  ->  BCF of the sites."""
    log_file = out.with_suffix(".log")
    mp = (f"{tool_path('bcftools')} mpileup -I -f {ref_fasta} -T {sites_file} -a AD,DP -q {opts['min_mapq']} "
          f"-Q {opts['min_baseq']} --max-depth {opts.get('max_depth', 1000)} -Ou " + " ".join(str(b) for b in bams))
    call = f"{tool_path('bcftools')} call -m " + (f"-C alleles -T {sites_file} " if with_alleles else f"-T {sites_file} ")
    tmp = out.with_suffix(".tmp.bcf")
    run(f"{mp} 2>>{log_file} | {call} -Ob -o {tmp} 2>>{log_file}")
    os.replace(tmp, out)


def read_site_calls(bcf: Path) -> dict:
    """{(chrom, pos): (ref, alt, gt, dp, ad)} for a single-sample BCF."""
    fmt = "%CHROM\t%POS\t%REF\t%ALT[\t%GT\t%DP\t%AD]\n"
    res = subprocess.run([tool_path("bcftools"), "query", "-f", fmt, str(bcf)], capture_output=True, text=True)
    if res.returncode != 0:
        raise PrepareError(f"bcftools query failed on {bcf}: {res.stderr[-300:]}")
    calls = {}
    for line in res.stdout.splitlines():
        f = line.split("\t")
        if len(f) < 7:
            continue
        calls[(f[0], int(f[1]))] = (f[2], f[3], f[4], f[5], f[6])
    return calls


def _parse_cs_sites(paf: Path, site_index: dict, min_mapq: int) -> dict:
    """Bases of an assembly at sites, from minimap2 PAF with cs tags: {(chrom, pos): base or None (ambiguous)}."""
    seen = {}
    with open(paf) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 12 or int(f[11]) < min_mapq:
                continue
            tags = dict((t[:2], t[5:]) for t in f[12:])
            if tags.get("tp", "P") != "P" or "cs" not in tags:
                continue
            tname, tstart, tend = f[5], int(f[7]), int(f[8])
            positions = site_index.get(tname)
            if not positions:
                continue
            lo = bisect.bisect_left(positions, tstart + 1)
            hi = bisect.bisect_right(positions, tend)
            if lo >= hi:
                continue
            wanted = positions[lo:hi]
            k = 0
            t = tstart  # 0-based position of the next target base
            for op, val in re.findall(r"([:*+\-~])([0-9a-z]+)", tags["cs"]):
                if k >= len(wanted):
                    break
                if op == ":":
                    n = int(val)
                    while k < len(wanted) and wanted[k] - 1 < t + n:
                        if wanted[k] - 1 >= t:
                            key = (tname, wanted[k])
                            seen[key] = "=" if key not in seen or seen[key] == "=" else None
                        k += 1
                    t += n
                elif op == "*":
                    while k < len(wanted) and wanted[k] - 1 < t:
                        k += 1
                    if k < len(wanted) and wanted[k] - 1 == t:
                        key = (tname, wanted[k])
                        base = val[1].upper()
                        seen[key] = base if key not in seen or seen[key] == base else None
                        k += 1
                    t += 1
                elif op == "-":
                    n = len(val)
                    while k < len(wanted) and wanted[k] - 1 < t + n:
                        if wanted[k] - 1 >= t:
                            seen[(tname, wanted[k])] = None
                        k += 1
                    t += n
                # '+' insertions do not consume target bases
    return seen


def genotype_assembly(sample: Sample, ref: dict, sites: pd.DataFrame, work: Path, opts: dict) -> dict:
    """Haploid calls of a genome assembly at the sites (minimap2 -x asm5)."""
    fasta = sample.units[0].files[0]
    paf = work / f"{sample.name}.asm5.paf"
    with Step(Path(str(paf) + ".done"), {"asm": str(fasta), "ref": str(ref["fasta"])}, [paf]) as st:
        if not st.done:
            mmi = minimap2_index(ref["fasta"], "asm5", opts["threads"])
            tmp = paf.with_suffix(".tmp")
            run(f"{tool_path('minimap2')} -cx asm5 --cs -t {opts['threads']} {mmi} {fasta} > {tmp} 2>> {work / (sample.name + '.asm5.log')}")
            os.replace(tmp, paf)
    index = defaultdict(list)
    for c, p in zip(sites["ref_chrom"], sites["pos"]):
        index[c].append(int(p))
    for c in index:
        index[c].sort()
    seen = _parse_cs_sites(paf, index, opts.get("min_mapq_asm", 5))
    calls = {}
    for c, p, r, a in zip(sites["ref_chrom"], sites["pos"], sites["ref"], sites["alt"]):
        b = seen.get((c, int(p)), "missing")
        if b == "missing" or b is None:
            continue
        base = r if b == "=" else b
        gt = "0/0" if base == r else ("1/1" if base == a else "./.")
        calls[(c, int(p))] = (r, a or ".", gt, "1", "1,0" if gt == "0/0" else ("0,1" if gt == "1/1" else "."))
    return calls


# ----------------------------------------------------------------------------------------------- output
def write_vcf(sites: pd.DataFrame, per_sample: dict, out: Path, meta: dict, min_depth: int,
              chrom_col: str = "chrom", pos_col: str = "pos") -> dict:
    """Multi-sample VCF at all sites (model chromosome names and marker IDs), missing where not called."""
    names = list(per_sample)
    contigs = meta.get("contigs", {})
    lines = []
    qc = {n: Counter() for n in names}
    depth_sum = {n: 0 for n in names}
    by_chrom = {n: Counter() for n in names}
    chrom_sites = Counter(sites["chrom"])
    for rec in sites.itertuples(index=False):
        key = (rec.ref_chrom, int(rec.pos_call))
        ref = rec.ref
        alt = rec.alt if rec.alt else ""
        if not alt:
            observed = Counter(a for n in names for a in per_sample[n].get(key, ("", ".", "", "", ""))[1].split(",")
                               if a in ("A", "C", "G", "T") and a != ref)
            alt = observed.most_common(1)[0][0] if observed else "."
        fields = []
        for n in names:
            call = per_sample[n].get(key)
            qc[n]["sites"] += 1
            if call is None:
                fields.append("./.:0:.")
                continue
            cref, calt, gt, dp, ad = call
            dpi = int(dp) if dp not in (".", "") else 0
            if dpi > 0:
                qc[n]["covered"] += 1
                depth_sum[n] += dpi
                by_chrom[n][rec.chrom] += 1
            alleles = [cref] + [a for a in calt.split(",") if a not in (".", "<*>")]
            gts = re.split(r"[/|]", gt)
            if "." in gts or dpi < min_depth or len(gts) != 2:
                fields.append(f"./.:{dpi}:{ad}")
                continue
            try:
                bases = [alleles[int(g)] for g in gts]
            except (IndexError, ValueError):
                fields.append(f"./.:{dpi}:{ad}")
                continue
            if any(b not in (ref, alt) for b in bases):
                qc[n]["other_allele"] += 1
                fields.append(f"./.:{dpi}:{ad}")
                continue
            g = sorted(0 if b == ref else 1 for b in bases)
            qc[n]["called"] += 1
            if dpi == 1:
                qc[n]["depth1"] += 1
            qc[n]["het" if g == [0, 1] else ("hom_alt" if g == [1, 1] else "hom_ref")] += 1
            # AD in REF,ALT order of the output record
            ad_out = ad
            if ad not in (".", "") and len(alleles) > 1:
                parts = ad.split(",")
                try:
                    ad_map = dict(zip(alleles, parts))
                    ad_out = f"{ad_map.get(ref, '0')},{ad_map.get(alt, '0')}"
                except Exception:
                    ad_out = ad
            fields.append(f"{g[0]}/{g[1]}:{dpi}:{ad_out}")
        info = f"MI={int(rec.model_index)}"
        if getattr(rec, "flipped", False):
            info += ";PANEL_SECOND_IS_REF"
        lines.append(f"{rec.chrom}\t{int(rec.pos)}\t{rec.id}\t{ref}\t{alt}\t.\t.\t{info}\tGT:DP:AD\t" + "\t".join(fields))
    header = ["##fileformat=VCFv4.2", f"##source=cropmetacast.prepare {VERSION}",
              f"##reference={meta.get('assembly', '')}"]
    for c, length in contigs.items():
        header.append(f"##contig=<ID={c}" + (f",length={length}>" if length else ">"))
    header += ['##INFO=<ID=MI,Number=1,Type=Integer,Description="0-based index of the marker in the model feature order">',
               '##INFO=<ID=PANEL_SECOND_IS_REF,Number=0,Type=Flag,Description="The reference base is the second panel allele; the model dosage counts REF here">',
               '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
               '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth at the site (reads passing mapping and base quality filters)">',
               '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths for REF and ALT">']
    for k, v in meta.get("extra", {}).items():
        header.append(f"##cropmetacast_{k}={v}")
    header.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(names))
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        fh.write("\n".join(header) + "\n")
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    gz = Path(str(out))
    run(f"{tool_path('bgzip')} -c {tmp} > {gz}.tmp && mv {gz}.tmp {gz}")
    tmp.unlink()
    run([tool_path("tabix"), "-f", "-p", "vcf", str(gz)])
    stats = {}
    for n in names:
        q = qc[n]
        total = q["sites"]
        stats[n] = {"sites": total, "covered": q["covered"], "site_coverage": round(q["covered"] / total, 4) if total else 0,
                    "called": q["called"], "call_rate": round(q["called"] / total, 4) if total else 0,
                    "mean_depth_covered": round(depth_sum[n] / q["covered"], 2) if q["covered"] else 0,
                    "het_rate": round(q["het"] / q["called"], 4) if q["called"] else 0,
                    "hom_alt_rate": round(q["hom_alt"] / q["called"], 4) if q["called"] else 0,
                    "depth1_share": round(q["depth1"] / q["called"], 4) if q["called"] else 0,
                    "expected_agreement": round(catalog.expected_agreement(q["depth1"] / q["called"]), 4) if q["called"] else None,
                    "other_allele_sites": q["other_allele"]}
        # very uneven coverage across chromosomes: typical of reads sorted by position when only the first
        # reads were used (--max-reads), or of a sample with chromosome losses / wrong reference
        frac = {c: by_chrom[n][c] / k for c, k in chrom_sites.items() if k >= 100}
        if len(frac) >= 3:
            top = float(max(frac.values()))
            low = sorted(c for c, f in frac.items() if top > 0.2 and f < 0.2 * top)
            stats[n]["low_coverage_chromosomes"] = ",".join(low)
            if low:
                log.warning("%s: very low site coverage on %s (best chromosome %.0f%%); if --max-reads was used, the "
                            "run's reads are probably sorted by position, so the first reads cover only part of the "
                            "genome. Use more reads or the whole run.", n, ",".join(low), 100 * top)
    return stats


# ----------------------------------------------------------------------------------------------- driver
def _resolve_sites(species, sites, dataset, models_dir):
    """('marker_set' name or None, DataFrame or None, kind)."""
    if sites is None or str(sites).lower() in ("model", "models", "default"):
        name = catalog.default_marker_set(species, dataset)
        return name, None, catalog.MARKER_SETS[name]["kind"]
    if isinstance(sites, pd.DataFrame):
        return "custom", sites, "genome"
    s = str(sites)
    if s.lower() in ("all", "genome", "whole-genome", "wg"):
        return "all", None, "all"
    if s in catalog.MARKER_SETS:
        return s, None, catalog.MARKER_SETS[s]["kind"]
    named = _marker_set_of_table(s)
    if named:
        return named, None, catalog.MARKER_SETS[named]["kind"]
    return "custom", load_site_file(s), "genome"


def _marker_set_of_table(path) -> str | None:
    """A site table that is a full model marker set (e.g. the model_sites_<species>.csv of the prediction step, with a
    'population' column HZAU, CUBIC or RIPR) is genotyped as that marker set, with its own reference handling."""
    p = Path(path)
    if not p.is_file() or not p.name.lower().endswith((".csv", ".tsv", ".txt")):
        return None
    try:
        head = pd.read_csv(p, sep=None, engine="python", nrows=3)
    except Exception:
        return None
    cols = {str(c).lower(): c for c in head.columns}
    if "population" not in cols:
        return None
    pops = pd.read_csv(p, sep=None, engine="python", usecols=[cols["population"]]).iloc[:, 0].astype(str).unique()
    if len(pops) == 1 and pops[0] in catalog.MARKER_SETS and catalog.MARKER_SETS[pops[0]]["from_reads"]:
        n = sum(1 for _ in open(p, encoding="utf-8", errors="replace")) - 1
        if n == catalog.MARKER_SETS[pops[0]]["n"]:
            return pops[0]
    return None


def genotypes(inputs, species, sites=None, out_dir="prepared", threads=4, *, dataset=None, models_dir=None,
              cache_dir=None, reference_fasta=None, transcripts=None, aligner="minimap2", max_reads=None,
              download="auto", connections=4, min_mapq=20, min_baseq=20, min_depth=1, chunk_reads=10_000_000,
              keep_bam=False, keep_reads=False, tmp_dir=None, name_by="sample_alias", impute=None,
              bam_assembly_hint=None, bam_reference=None, inbred=None, verbose=False, _parsed: Parsed | None = None) -> Path:
    """Genotypes of the input samples at the model marker sites; returns the path of a bgzipped VCF.

    inputs   directory, sample sheet (TSV/CSV: sample, file1[, file2] or accession), FASTQ/BAM/CRAM/FASTA
             files, run accessions (SRR/ERR/DRR) or project/sample accessions; a processed VCF is returned as is.
    species  rice, maize or canola.
    sites    None/'model' (marker set of the species or of `dataset`), a marker set name (HZAU, CUBIC, RIPR),
             a site file (VCF or chrom/pos/ref/alt table), or 'all' (whole-genome variant calling, for training).
    inbred   flag heterozygous rates above 2% (default: for the HZAU and CUBIC marker sets).
    Genotypes from one read are kept (min_depth 1) and heterozygous calls are kept (dosage 1); the QC table and page
    report the share of depth-1 calls, the expected agreement and the heterozygous rate (catalog.qc_warnings).
    """
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not any(getattr(h, "_cmc_prepare", False) for h in log.handlers):
        setup_logging(out_dir, verbose)
    parsed = _parsed or parse_inputs(inputs, "genotype", name_by=name_by, cache_dir=cache_root(cache_dir))
    if parsed.passthrough is not None:
        log.info("genotype input is a processed file; passed on unchanged: %s", parsed.passthrough)
        _write_manifest(out_dir, "genotype", {"passthrough": str(parsed.passthrough)})
        return Path(parsed.passthrough)
    if not parsed.samples:
        raise PrepareError("No genotype samples found in the input.")
    info = catalog.species_info(species)
    threads = max(1, int(threads or 4))
    opts = dict(threads=threads, aligner=aligner, max_reads=max_reads, download=download, connections=connections,
                min_mapq=min_mapq, min_baseq=min_baseq, chunk_reads=chunk_reads, keep_reads=keep_reads,
                cache_dir_root=cache_root(cache_dir), bam_reference=bam_reference)
    needed = ["samtools", "bcftools", "bgzip", "tabix"]
    kinds = set().union(*(s.kinds for s in parsed.samples))
    if kinds & {"fastq", "accession", "assembly"}:
        needed.append("bwa-mem2" if aligner == "bwa-mem2" and kinds & {"fastq", "accession"} else "minimap2")
    if "assembly" in kinds:
        needed.append("minimap2")
    from ._util import require
    require(*sorted(set(needed)))
    work = Path(tmp_dir).expanduser().resolve() if tmp_dir else out_dir / "tmp"
    gdir = work / "genotype"
    gdir.mkdir(parents=True, exist_ok=True)

    marker_set, site_df, site_kind = _resolve_sites(info["key"], sites, dataset, models_dir)
    log.info("genotyping %d samples (%s) at %s sites", len(parsed.samples), ", ".join(sorted(kinds)), marker_set)

    # reference: genome, or the transcript models for transcript-level SNPs (RIPR)
    if site_kind == "transcript":
        if not transcripts:
            from .references import build_ripr_pantranscriptome
            transcripts = str(build_ripr_pantranscriptome(cache_dir, models_dir, threads)["fasta"])
        tfa = Path(transcripts).expanduser().resolve()
        ref = ensure_genome(info["key"], cache_dir, fasta=str(tfa), threads=threads)
        ref["assembly"] = f"RIPR pan-transcriptome ({tfa.name})"
        ref["aliases"] = {}
    elif site_kind in ("array", "bin"):
        spec = catalog.MARKER_SETS[marker_set]
        raise PrepareError(f"The {marker_set} markers ({spec['coordinates']}) cannot be called from sequence data: "
                           f"{spec['needs']}. Give a processed genotype table instead (passed on unchanged).")
    else:
        ref = ensure_genome(info["key"], cache_dir, fasta=reference_fasta, threads=threads)
    if kinds & {"fastq", "accession"}:
        if aligner == "bwa-mem2":
            ref["bwa"] = bwa_mem2_index(ref["fasta"])
        else:
            ref["mmi"] = minimap2_index(ref["fasta"], "sr", threads)
    ref_names = fasta_names(Path(str(ref["fasta"]) + ".fai"))

    # sites
    if site_kind == "all":
        return _genotype_whole_genome(parsed.samples, ref, out_dir, gdir, dict(opts, inbred=inbred), info)
    if marker_set == "RIPR":
        log.warning(catalog.RIPR_EXPERIMENTAL)
    if site_df is None:
        site_df = load_marker_set(marker_set, models_dir)
    sites_used, site_summary = attach_reference(site_df, ref["fasta"], ref.get("aliases", {}))
    site_summary["marker_set"] = marker_set
    log.info("sites: %s", json.dumps(site_summary))
    sites_used["pos_call"] = sites_used["pos"]
    sites_file, with_alleles = write_bcftools_sites(sites_used, gdir / f"sites_{marker_set}.tsv.gz")
    sites_used.drop(columns=[c for c in ("genome_base",) if c in sites_used]).to_csv(out_dir / "sites_used.tsv.gz",
                                                                                   sep="\t", index=False)
    per_sample, align_stats = {}, {}
    for sample in parsed.samples:
        sdone = gdir / f"{sample.name}.calls.json.gz"
        params = {"caller": "mpileup -I | call -m (2)", "sample": [str(u) for u in sample.units], "sites": str(sites_file),
                  "q": min_mapq, "Q": min_baseq,
                  "ref": str(ref["fasta"]), "max_reads": max_reads, "aligner": aligner}
        with Step(gdir / f"{sample.name}.calls.done", params, [sdone]) as st:
            if not st.done:
                t0 = time.time()
                kind = next(iter(sample.kinds))
                stats = {}
                if kind == "assembly":
                    calls = genotype_assembly(sample, ref, sites_used, gdir, opts)
                    stats = {"input": "assembly"}
                else:
                    if kind in ("bam", "cram"):
                        bam = Path(sample.units[0].files[0])
                        calls, stats = _call_user_bam(bam, sample, ref, ref_names, sites_used, gdir, opts,
                                                      info, models_dir, bam_assembly_hint)
                    else:
                        bam, stats = align_sample(sample, ref, gdir, opts)
                        bcf = gdir / f"{sample.name}.sites.bcf"
                        call_sites([bam], ref["fasta"], sites_file, with_alleles, bcf, opts)
                        calls = read_site_calls(bcf)
                        if keep_bam:
                            (out_dir / "bam").mkdir(exist_ok=True)
                            for ext in ("", ".bai"):
                                shutil.move(str(bam) + ext, out_dir / "bam" / (bam.name + ext))
                        else:
                            for ext in ("", ".bai"):
                                Path(str(bam) + ext).unlink(missing_ok=True)
                stats["call_seconds"] = round(time.time() - t0, 1)
                with gzip.open(sdone, "wt") as fh:
                    json.dump({"calls": [[k[0], k[1], *v] for k, v in calls.items()], "stats": stats}, fh)
        with gzip.open(sdone, "rt") as fh:
            saved = json.load(fh)
        per_sample[sample.name] = {(r[0], int(r[1])): tuple(r[2:]) for r in saved["calls"]}
        align_stats[sample.name] = saved["stats"]
        log.info("%s: %d sites with reads", sample.name, len(per_sample[sample.name]))

    contigs = {}
    from .references import chrom_map
    inv = {v: k for k, v in chrom_map(sites_used["chrom"].unique(), ref_names, ref.get("aliases", {})).items()}
    for rc in dict.fromkeys(sites_used["ref_chrom"]):
        contigs[inv.get(rc, rc)] = ref_names.get(rc)
    if site_kind == "transcript":
        contigs = {}
    vcf = out_dir / "genotypes.vcf.gz"
    meta = {"assembly": ref["assembly"], "contigs": contigs,
            "extra": {"marker_set": marker_set, "species": info["key"],
                      "sites_total": site_summary["n_sites"], "sites_genotypable": site_summary["genotypable"],
                      "min_mapq": min_mapq, "min_baseq": min_baseq, "min_depth": min_depth,
                      "heterozygous_calls": "kept (dosage 1)"}}
    if marker_set == "RIPR":
        meta["extra"]["status"] = catalog.RIPR_EXPERIMENTAL
    stats = write_vcf(sites_used, per_sample, vcf, meta, min_depth)
    for n in stats:
        stats[n].update({k: v for k, v in align_stats.get(n, {}).items()})
        stats[n]["model_site_coverage"] = round(stats[n]["covered"] / site_summary["n_sites"], 4) if site_summary["n_sites"] else 0
        warn = catalog.qc_warnings(stats[n], marker_set, inbred)
        if marker_set == "RIPR":
            warn.insert(0, "experimental RIPR route (about 82% genotype agreement in the test)")
        stats[n]["qc_warnings"] = "; ".join(warn)
        for w in warn:
            log.warning("%s: %s", n, w)
    qc_dir = out_dir / "qc"
    qc_dir.mkdir(exist_ok=True)
    pd.DataFrame.from_dict(stats, orient="index").rename_axis("sample").to_csv(qc_dir / "genotype_qc.tsv", sep="\t")
    (qc_dir / "genotype_sites.json").write_text(json.dumps(site_summary, indent=1))
    result = vcf
    if impute:
        result = impute_beagle(vcf, out_dir, threads) if str(impute).lower() == "beagle" else vcf
    _write_manifest(out_dir, "genotype", {"vcf": str(vcf), "imputed": str(result) if result != vcf else None,
                                          "marker_set": marker_set, "reference": {k: str(v) for k, v in ref.items()},
                                          "status": "experimental" if marker_set == "RIPR" else "released",
                                          "min_depth": min_depth, "heterozygous_calls": "kept (dosage 1)",
                                          "sites": site_summary, "samples": [s.name for s in parsed.samples],
                                          "options": {k: v for k, v in opts.items() if k != "cache_dir_root"}})
    log.info("genotypes written: %s", vcf)
    return vcf


def _call_user_bam(bam, sample, ref, ref_names, sites_used, gdir, opts, info, models_dir, hint):
    """Calls on a user BAM/CRAM; maize B73 v4/v5 alignments get the sites lifted from AGPv3 with the chain files."""
    seqs = bam_assembly(bam)
    shared = {k for k in seqs if k in ref_names and seqs[k] == ref_names[k]}
    stats = {"input": "bam"}
    if len(shared) >= max(1, 0.8 * len(set(sites_used["ref_chrom"]))):
        bcf = gdir / f"{sample.name}.sites.bcf"
        sf = gdir / f"sites_for_{sample.name}.tsv.gz"
        sf, wa = write_bcftools_sites(sites_used, sf)
        call_sites([bam], ref["fasta"], sf, wa, bcf, opts)
        return read_site_calls(bcf), stats
    # Same assembly under other sequence names (chr01 vs 1)?
    by_len = {}
    for k, v in seqs.items():
        by_len.setdefault(v, []).append(k)
    rename = {rc: by_len[ref_names[rc]][0] for rc in set(sites_used["ref_chrom"])
              if len(by_len.get(ref_names[rc], [])) == 1}
    if len(rename) >= 0.8 * len(set(sites_used["ref_chrom"])):
        raise PrepareError(f"{bam.name} uses other sequence names than the reference ({list(rename.items())[:2]}...). "
                           "Rename the BAM header (samtools reheader) or give the matching FASTA with --reference-fasta.")
    if info["key"] == "maize":
        chr1 = seqs.get("1") or seqs.get("chr1") or seqs.get("Chr1")
        target = hint or MAIZE_CHR1.get(chr1)
        if target in ("v4", "v5"):
            return _call_lifted(bam, sample, sites_used, gdir, opts, info, models_dir, target), {"input": f"bam (B73 {target}, sites lifted)"}
    raise PrepareError(f"{bam.name} is not aligned to {ref['assembly']} (sequence lengths differ). "
                       "Re-align the reads (give FASTQ) or give the matching reference with --reference-fasta.")


def _call_lifted(bam, sample, sites_used, gdir, opts, info, models_dir, target):
    """Carry AGPv3 sites to B73 v4/v5 with the chain files, call there and report calls under the AGPv3 sites."""
    from .references import chrom_map
    from .sites import COMPLEMENT, fetch_bases
    if not opts.get("bam_reference"):
        raise PrepareError(f"{bam.name} is aligned to B73 {target}. Give that assembly's FASTA with --bam-reference "
                           "so the AGPv3 marker sites can be carried to it (chain files of the models record).")
    tgt = ensure_genome(info["key"], opts.get("cache_dir_root"), fasta=opts["bam_reference"], threads=opts["threads"])
    tnames = fasta_names(Path(str(tgt["fasta"]) + ".fai"))
    lifted, summ = lift_sites(sites_used, maize_chain_files(target, models_dir))
    log.info("%s: AGPv3 sites carried to B73 %s: %s", sample.name, target, summ)
    if lifted.empty:
        return {}
    cm = chrom_map(lifted["lift_chrom"].unique(), tnames, {})
    lifted = lifted[lifted["lift_chrom"].map(cm).notna()].copy()
    lifted["t_chrom"] = lifted["lift_chrom"].map(cm)
    lifted["t_base"] = fetch_bases(tgt["fasta"], lifted["t_chrom"], lifted["lift_pos"])
    minus = lifted["lift_strand"] == "-"
    lifted["t_ref"] = np.where(minus, lifted["ref"].str.translate(COMPLEMENT), lifted["ref"])
    lifted["t_alt"] = np.where(minus, lifted["alt"].str.translate(COMPLEMENT), lifted["alt"])
    ok = (lifted["t_base"] == lifted["t_ref"]) | (lifted["t_base"] == lifted["t_alt"])
    log.info("%s: %d of %d lifted sites have a matching reference base on B73 %s", sample.name, int(ok.sum()), len(lifted), target)
    lifted = lifted[ok].copy()
    other = np.where(lifted["t_base"] == lifted["t_ref"], lifted["t_alt"], lifted["t_ref"])
    tsites = pd.DataFrame({"ref_chrom": lifted["t_chrom"], "pos": lifted["lift_pos"], "ref": lifted["t_base"], "alt": other})
    order = {n: i for i, n in enumerate(tnames)}
    tsites = tsites.assign(_o=tsites["ref_chrom"].map(order)).sort_values(["_o", "pos"]).drop(columns="_o")
    tsites = tsites.drop_duplicates(["ref_chrom", "pos"])
    sf, wa = write_bcftools_sites(tsites, gdir / f"sites_{sample.name}_{target}.tsv.gz")
    bcf = gdir / f"{sample.name}.sites_{target}.bcf"
    call_sites([bam], tgt["fasta"], sf, wa, bcf, opts)
    raw = read_site_calls(bcf)
    calls = {}
    for rec in lifted.itertuples(index=False):
        c = raw.get((rec.t_chrom, int(rec.lift_pos)))
        if c is None:
            continue
        cref, calt, gt, dp, ad = c
        if rec.lift_strand == "-":
            cref, calt = cref.translate(COMPLEMENT), calt.translate(COMPLEMENT)
        calls[(rec.ref_chrom, int(rec.pos))] = (cref, calt, gt, dp, ad)
    return calls


def _genotype_whole_genome(samples, ref, out_dir, gdir, opts, info):
    """Joint variant calling over the whole genome (for training on a new population)."""
    bams = []
    for s in samples:
        kind = next(iter(s.kinds))
        if kind in ("bam", "cram"):
            bams.append(Path(s.units[0].files[0]))
        elif kind == "assembly":
            raise PrepareError("Whole-genome calling from assemblies is not supported; give reads or BAM files.")
        else:
            bam, _ = align_sample(s, ref, gdir, opts)
            bams.append(bam)
    names = fasta_names(Path(str(ref["fasta"]) + ".fai"))
    parts = []

    def one(chrom):
        part = gdir / f"wg_{chrom}.bcf"
        done = Path(str(part) + ".done")
        if not done.exists():
            mp = (f"{tool_path('bcftools')} mpileup -f {ref['fasta']} -r {chrom} -a AD,DP -q {opts['min_mapq']} "
                  f"-Q {opts['min_baseq']} -Ou " + " ".join(str(b) for b in bams))
            run(f"{mp} 2>>{gdir / 'wg.log'} | {tool_path('bcftools')} call -mv -Ob -o {part} 2>>{gdir / 'wg.log'}")
            done.write_text("ok")
        return part

    with ThreadPoolExecutor(max_workers=opts["threads"]) as ex:
        parts = list(ex.map(one, list(names)))
    vcf = out_dir / "genotypes_wholegenome.vcf.gz"
    # biallelic SNPs only, the form train and predict read (indels and multiallelic sites are dropped)
    run(f"{tool_path('bcftools')} concat -Ou " + " ".join(str(p) for p in parts)
        + f" | {tool_path('bcftools')} view -m2 -M2 -v snps -Oz -o {vcf}")
    run([tool_path("tabix"), "-f", "-p", "vcf", str(vcf)])
    stats = vcf_sample_qc(vcf)
    qc_dir = out_dir / "qc"
    qc_dir.mkdir(exist_ok=True)
    for n, st in stats.items():
        warn = catalog.qc_warnings(st, None, opts.get("inbred"))
        st["qc_warnings"] = "; ".join(warn)
        for w in warn:
            log.warning("%s: %s", n, w)
    pd.DataFrame.from_dict(stats, orient="index").rename_axis("sample").to_csv(qc_dir / "genotype_qc.tsv", sep="\t")
    _write_manifest(out_dir, "genotype", {"vcf": str(vcf), "mode": "whole genome",
                                          "reference": {k: str(v) for k, v in ref.items()},
                                          "heterozygous_calls": "kept (dosage 1)",
                                          "samples": list(stats)})
    return vcf


def vcf_sample_qc(vcf) -> dict:
    """Per-sample QC of a multi-sample VCF (whole-genome calls): sites, called genotypes, call rate, heterozygous and
    homozygous-ALT rates, mean depth of called genotypes, share of depth-1 calls and the expected agreement."""
    names = subprocess.run([tool_path("bcftools"), "query", "-l", str(vcf)], check=True, capture_output=True,
                           text=True).stdout.split()
    n = len(names)
    sites = 0
    called, het, hom_alt, depth1 = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    depth = np.zeros(n, np.int64)
    proc = subprocess.Popen([tool_path("bcftools"), "query", "-f", "[%GT:%DP\t]\n", str(vcf)], stdout=subprocess.PIPE,
                            text=True)
    for line in proc.stdout:
        sites += 1
        for i, cell in enumerate(line.rstrip("\t\n").split("\t")[:n]):
            gt, _, dp = cell.partition(":")
            if "." in gt:
                continue
            a = gt.replace("|", "/").split("/")
            called[i] += 1
            if a[0] != a[-1]:
                het[i] += 1
            elif a[0] != "0":
                hom_alt[i] += 1
            d = int(dp) if dp.isdigit() else 0
            depth[i] += d
            depth1[i] += d == 1
    proc.wait()
    out = {}
    for i, name in enumerate(names):
        c = int(called[i])
        out[name] = {"sites": sites, "called": c, "call_rate": round(c / sites, 4) if sites else 0,
                     "mean_depth_covered": round(float(depth[i]) / c, 2) if c else 0,
                     "het_rate": round(het[i] / c, 4) if c else 0, "hom_alt_rate": round(hom_alt[i] / c, 4) if c else 0,
                     "depth1_share": round(depth1[i] / c, 4) if c else 0,
                     "expected_agreement": round(catalog.expected_agreement(depth1[i] / c), 4) if c else None}
    return out


def impute_beagle(vcf: Path, out_dir: Path, threads: int) -> Path:
    """Optional imputation with Beagle 5 (java). Not used by default: the models fill missing markers themselves."""
    beagle = tool_path("beagle")
    prefix = out_dir / "genotypes.imputed"
    run([beagle, f"gt={vcf}", f"out={prefix}", f"nthreads={threads}"])
    out = Path(str(prefix) + ".vcf.gz")
    run([tool_path("tabix"), "-f", "-p", "vcf", str(out)])
    return out


def _write_manifest(out_dir: Path, part: str, entry: dict):
    path = Path(out_dir) / "prepare_manifest.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[part] = {**entry, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    data.setdefault("tools", tool_report(["minimap2", "bwa-mem2", "samtools", "bcftools", "kallisto", "fasterq-dump"]))
    data["cropmetacast_prepare"] = VERSION
    path.write_text(json.dumps(data, indent=1, default=str))
