"""Genotype and expression readers that put the columns into model order for the user.

Rice HZAU models: VCF/VCF.gz, PLINK .bed/.bim/.fam, HapMap or a table (CSV/TSV/TXT/XLSX), matched to the
63,582 RiceVarMap v2 SNPs by chromosome and position on IRGSP-1.0 (or by RiceVarMap SNP ID in a table);
alleles are checked against REF/ALT and the dosage is turned to count the ALT allele, as in training.
Rice210, IPK and RIPR models: a table whose rows or columns carry the model's identifiers (bins, array SNP
names, transcript SNP IDs, gene IDs), in any order. Sample names are taken from the file itself.
Missing markers stay missing (NaN); each model fills them with its training mean, as at fit time.
"""
from __future__ import annotations

import csv
import gzip
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .inspector import InputError

_MISSING = {"", "NA", "NAN", "N", ".", "./.", ".|.", "--", "?", "NONE", "NULL", "-"}
_IUPAC = {"A": "AA", "C": "CC", "G": "GG", "T": "TT", "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC"}
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def chrom_number(name):
    """1-12 for rice chromosome names written as 1, 01, chr1, Chr01, chr01 or Os01; None otherwise."""
    match = re.fullmatch(r"(?:chr|chromosome|os)?[_ ]?0*(\d{1,2})", str(name).strip(), re.I)
    if not match:
        return None
    value = int(match.group(1))
    return value if 1 <= value <= 12 else None


@lru_cache(maxsize=1)
def hzau_snps() -> dict:
    """The 63,582 HZAU model SNPs (feature_ids/rice/HZAU_snps.csv: chrom, pos, id, ref, alt), in model order."""
    path = Path(MODELS_DIR) / "feature_ids" / "rice" / "HZAU_snps.csv"
    frame = pd.read_csv(path, dtype={"chrom": str, "id": str, "ref": str, "alt": str})
    chrom = np.array([chrom_number(c) for c in frame["chrom"]])
    if any(c is None for c in chrom):
        raise InputError("feature_ids/rice/HZAU_snps.csv has an unexpected chromosome name.")
    pos = frame["pos"].to_numpy(np.int64)
    ids = frame["id"].astype(str).to_numpy()
    from . import multispecies as ms
    model_ids = ms.model_feature_ids("HZAU_leaf")
    if model_ids is not None and not np.array_equal(np.asarray(model_ids["G"]).astype(str), ids):
        raise InputError("feature_ids/rice/HZAU_snps.csv does not follow the model feature order.")
    ref = frame["ref"].str.upper().to_numpy()
    alt = frame["alt"].str.upper().to_numpy()
    index = {(int(c), int(p)): i for i, (c, p) in enumerate(zip(chrom, pos))}
    return dict(ids=ids, chrom=chrom.astype(int), pos=pos, ref=ref, alt=alt, index=index,
                id_index={x: i for i, x in enumerate(ids)})


def _open_text(path):
    path = Path(path)
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace")
    return open(path, "rt", encoding="utf-8-sig", errors="replace")


def _new_stats():
    return dict(records_read=0, sites_matched=0, flipped=0, allele_mismatch=0, not_snp=0, duplicate=0,
                haploid_calls=0, calls_with_other_allele=0)


def _gt_value(gt, contrib, stats):
    if gt in (".", "./.", ".|.", ""):
        return np.nan
    parts = re.split(r"[/|]", gt)
    if len(parts) == 1:
        parts = parts * 2
        stats["haploid_calls"] += 1
    if len(parts) != 2:
        return np.nan
    total = 0.0
    for x in parts:
        if x == "." or not x.isdigit() or int(x) >= len(contrib):
            return np.nan
        value = contrib[int(x)]
        if value is None:
            stats["calls_with_other_allele"] += 1
            return np.nan
        total += value
    return total


def _vcf_at_sites(path, sites):
    """Stream a VCF and keep only the model SNPs; returns samples, matrix (samples x sites), stats."""
    index, ref, alt = sites["index"], sites["ref"], sites["alt"]
    samples, G, stats, meta = None, None, _new_stats(), {}
    used = np.zeros(len(ref), bool)
    with _open_text(path) as fh:
        for line in fh:
            if line.startswith("##"):
                if line.startswith("##reference="):
                    meta["reference"] = line.strip().split("=", 1)[1]
                continue
            if line.startswith("#CHROM"):
                samples = line.rstrip("\r\n").split("\t")[9:]
                if not samples:
                    raise InputError("The VCF has no sample columns.")
                if len(samples) != len(set(samples)):
                    raise InputError("The VCF header has duplicate sample names.")
                G = np.full((len(ref), len(samples)), np.nan, np.float32)
                continue
            if not line.strip():
                continue
            if samples is None:
                raise InputError("The VCF is missing the #CHROM header line.")
            stats["records_read"] += 1
            head = line.split("\t", 5)
            c = chrom_number(head[0])
            if c is None:
                continue
            try:
                k = index.get((c, int(head[1])))
            except ValueError:
                continue
            if k is None:
                continue
            r = head[3].upper()
            if len(r) != 1:
                stats["not_snp"] += 1
                continue
            if used[k]:
                stats["duplicate"] += 1
                continue
            alleles = [r] + [a.upper() for a in head[4].split(",")]
            pr, pa = ref[k], alt[k]
            if r == pr:
                pass
            elif r == pa:
                stats["flipped"] += 1
            else:
                stats["allele_mismatch"] += 1
                continue
            contrib = [1.0 if a == pa else 0.0 if a == pr else None for a in alleles]
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9 + len(samples):
                raise InputError(f"VCF line for {head[0]}:{head[1]} has {len(fields) - 9} genotype columns, "
                                 f"expected {len(samples)}.")
            fmt = fields[8].split(":")
            if "GT" not in fmt:
                raise InputError("The VCF FORMAT column has no GT field.")
            gi = fmt.index("GT")
            cache = {}
            row = np.empty(len(samples), np.float32)
            for j, entry in enumerate(fields[9:]):
                parts = entry.split(":", gi + 1)
                gt = parts[gi] if len(parts) > gi else "."
                value = cache.get(gt)
                if value is None:
                    value = cache[gt] = _gt_value(gt, contrib, stats)
                row[j] = value
            G[k] = row
            used[k] = True
            stats["sites_matched"] += 1
    if samples is None:
        raise InputError("The VCF is missing the #CHROM header line.")
    return samples, G.T.astype(float), stats, meta


def _plink_at_sites(path, sites):
    prefix = Path(path).with_suffix("")
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None, dtype=str)
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)
    if bim.shape[1] != 6 or fam.shape[1] != 6:
        raise InputError("PLINK .bim and .fam files must each have 6 columns.")
    samples = fam[1].astype(str).tolist()
    if len(samples) != len(set(samples)):
        raise InputError("The PLINK .fam file has duplicate sample IDs (column 2).")
    n, m = len(samples), len(bim)
    bps = (n + 3) // 4
    bed = prefix.with_suffix(".bed")
    if bed.stat().st_size != 3 + bps * m:
        raise InputError("The PLINK .bed file does not match the .bim/.fam files or is not SNP-major.")
    with open(bed, "rb") as fh:
        if fh.read(3) != b"\x6c\x1b\x01":
            raise InputError("The PLINK .bed file is not in SNP-major binary format.")
    raw = np.memmap(bed, dtype=np.uint8, mode="r", offset=3, shape=(m, bps))
    G = np.full((len(sites["ref"]), n), np.nan, np.float32)
    stats = _new_stats()
    stats["records_read"] = m
    used = np.zeros(len(sites["ref"]), bool)
    lookup = np.array([2, np.nan, 1, 0], np.float32)
    for row, (c, p, a1, a2) in enumerate(zip(bim[0], bim[3], bim[4], bim[5])):
        cn = chrom_number(c)
        if cn is None:
            continue
        try:
            k = sites["index"].get((cn, int(p)))
        except ValueError:
            continue
        if k is None:
            continue
        a1, a2 = str(a1).upper(), str(a2).upper()
        if len(a1) != 1 or len(a2) != 1:
            stats["not_snp"] += 1
            continue
        if used[k]:
            stats["duplicate"] += 1
            continue
        pr, pa = sites["ref"][k], sites["alt"][k]
        codes = ((np.asarray(raw[row])[:, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3).reshape(-1)[:n]
        count_a1 = lookup[codes]
        if a1 == pa and a2 in (pr, "0", "."):
            value = count_a1
        elif a1 == pr and a2 in (pa, "0", "."):
            value = 2 - count_a1
            stats["flipped"] += 1
        elif a1 in ("0", ".") and a2 == pr:
            value = count_a1
        elif a1 in ("0", ".") and a2 == pa:
            value = 2 - count_a1
        else:
            stats["allele_mismatch"] += 1
            continue
        G[k] = value
        used[k] = True
        stats["sites_matched"] += 1
    return samples, G.T.astype(float), stats, {}


def _call_value(call, pr, pa):
    call = re.sub(r"[/|]", "", str(call)).strip().upper()
    if call in _MISSING or not call:
        return np.nan
    if len(call) == 1:
        call = _IUPAC.get(call, "")
    if len(call) != 2 or any(b not in (pr, pa) for b in call):
        return None
    return float(call.count(pa))


def _hapmap_at_sites(path, sites):
    G, stats, samples = None, _new_stats(), None
    used = np.zeros(len(sites["ref"]), bool)
    with _open_text(path) as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        if len(header) < 12 or header[0].lower() not in ("rs#", "rs"):
            raise InputError("The HapMap file is missing the standard 11-column header.")
        samples = header[11:]
        G = np.full((len(sites["ref"]), len(samples)), np.nan, np.float32)
        for line in fh:
            stats["records_read"] += 1
            a = line.rstrip("\r\n").split("\t")
            if len(a) < 12:
                continue
            cn = chrom_number(a[2])
            if cn is None:
                continue
            try:
                k = sites["index"].get((cn, int(a[3])))
            except ValueError:
                continue
            if k is None:
                continue
            if used[k]:
                stats["duplicate"] += 1
                continue
            pr, pa = sites["ref"][k], sites["alt"][k]
            alleles = set(a[1].upper().split("/"))
            if not alleles <= {pr, pa}:
                stats["allele_mismatch"] += 1
                continue
            row = np.full(len(samples), np.nan, np.float32)
            for j, call in enumerate(a[11:]):
                value = _call_value(call, pr, pa)
                if value is None:
                    stats["calls_with_other_allele"] += 1
                else:
                    row[j] = value
            G[k] = row
            used[k] = True
            stats["sites_matched"] += 1
    return samples, G.T.astype(float), stats, {}


def _read_frame(path):
    """A table with sample or feature names in the first column and in the header (CSV/TSV/TXT[.gz] or XLSX).
    Numbers are parsed by pandas; the usual missing-value codes become NaN; the first column stays text."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith(".xlsx"):
        with pd.ExcelFile(path) as book:
            for sheet in book.sheet_names:
                frame = pd.read_excel(book, sheet_name=sheet, dtype=object)
                if not frame.dropna(how="all").empty:
                    frame = frame.dropna(how="all").dropna(axis=1, how="all")
                    frame.iloc[:, 0] = frame.iloc[:, 0].astype(str)
                    return frame
        raise InputError("The workbook has no data sheet.")
    if not name.endswith((".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".txt.gz")):
        raise InputError("Tables must be CSV, TSV, TXT (optionally .gz) or XLSX.")
    skip = 0
    with _open_text(path) as fh:
        first = fh.readline()
        while first.startswith("#"):
            skip += 1
            first = fh.readline()
    sep = "\t" if "\t" in first else "," if "," in first else ";" if ";" in first else r"\s+"
    # the name of the first column, read from the first line (pandas is slow to read only the header of a wide table)
    cell = first.split()[0] if sep == r"\s+" else next(csv.reader([first.rstrip("\r\n")], delimiter=sep))[0]
    first_name = cell.strip() or "Unnamed: 0"
    # pandas' own missing-value codes are applied here; the other codes of _MISSING stay text and are treated as
    # missing by _numeric_block and the call readers (a per-column na_values list is very slow for wide tables)
    return pd.read_csv(path, sep=sep, skiprows=skip, dtype={first_name: str}, keep_default_na=True,
                       engine="c" if sep != r"\s+" else "python")


def _numeric_block(block):
    """float matrix of a block whose numeric columns pandas has parsed; other text counts as bad cells."""
    out = np.empty(block.shape, float)
    kinds = np.array([d.kind for d in block.dtypes])
    numeric = np.isin(kinds, list("fiub"))
    if numeric.any():
        out[:, numeric] = block.iloc[:, np.flatnonzero(numeric)].to_numpy(float)
    bad = 0
    other = np.flatnonzero(~numeric)
    if other.size:
        sub = block.iloc[:, other]
        cells = pd.Series(sub.to_numpy(dtype=object).ravel())
        text = cells.astype(str).str.strip()
        number = pd.to_numeric(text, errors="coerce")
        missing = cells.isna() | text.str.upper().isin(_MISSING)
        bad = int((number.isna() & ~missing).sum())
        out[:, other] = number.to_numpy(float).reshape(sub.shape)
    return out, bad


def read_table_by_ids(path, ids, what, alias=None, allow_calls=None):
    """Align a table to `ids` by identifier, whichever way round it is written.

    alias: optional function mapping an identifier written in the file to a model index (e.g. chromosome and
    position); allow_calls: optional function (raw cell, model index) -> dosage for nucleotide calls.
    Returns samples, matrix (samples x len(ids)), dict of statistics."""
    frame = _read_frame(path)
    if frame.shape[1] < 2:
        raise InputError(f"The {what} table needs identifiers in the first column or in the header row.")
    position = {str(x): i for i, x in enumerate(ids)}

    def lookup(label):
        label = str(label).strip()
        k = position.get(label)
        if k is None and alias is not None:
            k = alias(label)
        return k

    header = [str(x).strip() for x in frame.columns[1:]]
    rows = [str(x).strip() for x in frame.iloc[:, 0]]
    head_hits = sum(lookup(x) is not None for x in header)
    row_hits = sum(lookup(x) is not None for x in rows)
    if not head_hits and not row_hits:
        raise InputError(f"None of the {what} identifiers of this model were found in the first column or the header row.")
    body = frame.iloc[:, 1:]
    transposed = head_hits < row_hits
    if not transposed:
        samples, features = rows, header
        orientation = "lines in rows"
    else:
        samples, features = header, rows
        orientation = "lines in columns"
    if len(samples) != len(set(samples)):
        raise InputError(f"The {what} table has duplicate line names.")
    keys = [lookup(x) for x in features]
    seen = {}
    for j, k in enumerate(keys):
        if k is not None and k in seen:
            raise InputError(f"The {what} table lists the same model feature twice ({features[seen[k]]} and {features[j]}).")
        if k is not None:
            seen[k] = j
    cols = [j for j, k in enumerate(keys) if k is not None]
    if transposed:                 # features in rows: convert column by column (one column per line), then transpose
        values, bad = _numeric_block(body.iloc[cols, :])
        values = values.T
    else:
        values, bad = _numeric_block(body.iloc[:, cols])
    if bad and allow_calls is not None:
        raw = (body.iloc[cols, :].T if transposed else body.iloc[:, cols]).to_numpy(dtype=object)
        values = np.full(raw.shape, np.nan)
        bad = 0
        for jj, j in enumerate(cols):
            k = keys[j]
            for i in range(raw.shape[0]):
                v = allow_calls(raw[i, jj], k)
                if v is None:
                    bad += 1
                else:
                    values[i, jj] = v
    if bad:
        raise InputError(f"The {what} table has {bad} cells that are neither numbers nor missing-value codes.")
    matrix = np.full((len(samples), len(ids)), np.nan)
    matrix[:, [keys[j] for j in cols]] = values
    return samples, matrix, dict(orientation=orientation, features_in_file=len(features), features_matched=len(cols))


def hzau_genotypes(path):
    """Genotype file -> (samples, n x 63,582 ALT dosage, info) for the HZAU rice models."""
    sites = hzau_snps()
    path = Path(path)
    name = path.name.lower()
    warnings = []
    if name.endswith((".vcf", ".vcf.gz")):
        samples, G, stats, meta = _vcf_at_sites(path, sites)
        fmt = "VCF"
    elif path.suffix.lower() in (".bed", ".bim", ".fam"):
        samples, G, stats, meta = _plink_at_sites(path, sites)
        fmt = "PLINK"
    elif name.endswith((".hmp", ".hmp.txt", ".hmp.gz", ".hmp.txt.gz", ".hapmap", ".hapmap.gz")):
        samples, G, stats, meta = _hapmap_at_sites(path, sites)
        fmt = "HapMap"
    else:
        def alias(label):
            match = re.fullmatch(r"(?:chr|os)?0*(\d{1,2})[_:\-](\d+)", label, re.I)
            if match:
                return sites["index"].get((int(match.group(1)), int(match.group(2))))
            return sites["id_index"].get(label)

        samples, G, stats = read_table_by_ids(path, sites["ids"], "genotype", alias=alias,
                                              allow_calls=lambda v, k: _call_value(v, sites["ref"][k], sites["alt"][k]))
        stats["sites_matched"] = stats["features_matched"]
        fmt, meta = "table", {}
        warnings.append("Genotype table: numeric values are taken as the number of ALT alleles of the RiceVarMap v2 SNP "
                        "(columns ref and alt of feature_ids/rice/HZAU_snps.csv); a table without alleles cannot be "
                        "checked for allele direction.")
    finite = G[np.isfinite(G)]
    if finite.size and (finite.min() < 0 or finite.max() > 2):
        raise InputError("Genotype values must be 0, 1 or 2 copies of the ALT allele.")
    if stats.get("flipped"):
        warnings.append(f"{stats['flipped']} SNPs had REF and ALT the other way round; the dosage was turned to count "
                        "the RiceVarMap ALT allele.")
    if stats.get("allele_mismatch"):
        warnings.append(f"{stats['allele_mismatch']} SNPs at model positions carried other alleles than the model SNP "
                        "and were treated as missing (check that the coordinates are on IRGSP-1.0).")
    if stats.get("calls_with_other_allele"):
        warnings.append(f"{stats['calls_with_other_allele']} genotype calls had an allele other than REF or ALT of the "
                        "model SNP and were treated as missing.")
    if stats.get("haploid_calls"):
        warnings.append(f"{stats['haploid_calls']} haploid genotype calls were read as homozygous.")
    info = dict(format=fmt, reference=meta.get("reference"), **{k: int(v) for k, v in stats.items() if isinstance(v, (int, np.integer))},
                orientation=stats.get("orientation"))
    return list(map(str, samples)), G, info, warnings


# ------------------------------------------------------------------ what kind of input is this?
RAW_SUFFIXES = (".fastq", ".fq", ".fastq.gz", ".fq.gz", ".fastq.bz2", ".fq.bz2", ".fasta", ".fa", ".fna", ".fas",
                ".fasta.gz", ".fa.gz", ".fna.gz", ".fas.gz", ".bam", ".cram", ".sam")
ACCESSION = re.compile(r"[SED]RR\d{4,}", re.I)          # SRA, ENA and DDBJ run accessions (SRR..., ERR..., DRR...)
VCF_SUFFIXES = (".vcf", ".vcf.gz", ".vcf.bgz")
HAPMAP_SUFFIXES = (".hmp", ".hmp.txt", ".hmp.gz", ".hmp.txt.gz", ".hapmap", ".hapmap.gz")
TABLE_SUFFIXES = (".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".txt.gz", ".xlsx")


def classify_input(item) -> str:
    """'accession' (SRR/ERR/DRR run), 'raw' (FASTQ, FASTA, BAM, CRAM, SAM), 'vcf', 'bcf', 'plink', 'hapmap', 'npz',
    'table' or 'unknown'. Only the name is used; nothing is read."""
    text = str(item).strip()
    if ACCESSION.fullmatch(text) and not Path(text).exists():
        return "accession"
    name = Path(text).name.lower()
    if name.endswith(RAW_SUFFIXES):
        return "raw"
    if name.endswith(VCF_SUFFIXES):
        return "vcf"
    if name.endswith(".bcf"):
        return "bcf"
    if Path(name).suffix in (".bed", ".bim", ".fam"):
        return "plink"
    if name.endswith(HAPMAP_SUFFIXES):
        return "hapmap"
    if name.endswith(".npz"):
        return "npz"
    if name.endswith(TABLE_SUFFIXES):
        return "table"
    return "unknown"


_EXPRESSION_ID = re.compile(
    r"(Zm\d{5}e[ab]\d+|Zm00001d\d+|GRMZM\d|AC\d{6}\.\d_FG|Os\.\d+\.\d+\.\w+_at|AFFX-|LOC_Os\d\dg|Os\d\dg\d{7}|"
    r"Os\d\dt\d{7}|Bna[AC]\d\dg|BnaAnng|BnaCnng|Bo\d+g\d+|Cab\d+|maker-|augustus|snap-|genemark)", re.I)


def looks_like_expression(path, n=2000) -> bool:
    """True when the first column or the header of a table holds gene or transcript identifiers (maize B73, rice
    probe sets or genes, Brassica genes) rather than markers or SNP identifiers."""
    try:
        frame = _read_frame(path)
    except Exception:
        return False
    header = [str(x) for x in frame.columns[1:n + 1]]
    rows = [str(x) for x in frame.iloc[:n, 0]]
    for labels in (header, rows):
        if labels and sum(bool(_EXPRESSION_ID.match(x.strip())) for x in labels) >= 0.5 * len(labels):
            return True
    return False


def bcf_to_vcf(path, out_dir) -> Path:
    """Convert a BCF file to VCF.gz with pysam or with bcftools on the PATH; returns the new path."""
    import shutil
    import subprocess
    path, out_dir = Path(path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (path.name[:-4] + ".vcf.gz")
    try:
        import pysam  # noqa: F401
    except ImportError:
        pysam = None
    if pysam is not None:
        with pysam.VariantFile(str(path)) as source, gzip.open(out, "wt") as sink:
            sink.write(str(source.header))
            for record in source:
                sink.write(str(record))
        return out
    exe = shutil.which("bcftools")
    if exe is None:
        raise InputError(f"{path.name}: reading BCF needs bcftools on the PATH or the Python package pysam. Install one "
                         "of them (conda install -c bioconda bcftools) or convert the file first: "
                         f"bcftools view -Oz -o {path.name[:-4]}.vcf.gz {path.name}")
    done = subprocess.run([exe, "view", "-Oz", "-o", str(out), str(path)], capture_output=True, text=True)
    if done.returncode != 0 or not out.is_file():
        raise InputError(f"{path.name}: bcftools could not read the file ({done.stderr.strip()[:300]}).")
    return out


def merge_lines(parts, what="genotype"):
    """Join (samples, matrix, info, warnings) read from several files with the same feature order: the lines are the
    union of the lines of all files, and a value missing in one file is taken from another. Values that differ
    between files for the same line and feature are set to missing (with a warning)."""
    if len(parts) == 1:
        return parts[0]
    samples, index = [], {}
    for names, _, _, _ in parts:
        for x in names:
            if x not in index:
                index[x] = len(samples)
                samples.append(x)
    width = parts[0][1].shape[1]
    if any(m.shape[1] != width for _, m, _, _ in parts):
        raise InputError(f"The {what} files do not have the same feature order.")
    out = np.full((len(samples), width), np.nan)
    conflicts = 0
    for names, matrix, _, _ in parts:
        rows = [index[x] for x in names]
        current = out[rows]
        both = np.isfinite(current) & np.isfinite(matrix)
        differ = both & (current != matrix)
        conflicts += int(differ.sum())
        merged = np.where(np.isfinite(current), current, matrix)
        merged[differ] = np.nan
        out[rows] = merged
    warnings = list(dict.fromkeys(w for _, _, _, ws in parts for w in ws))
    warnings.append(f"{len(parts)} {what} files were joined: {len(samples)} lines in total.")
    if conflicts:
        warnings.append(f"{conflicts} {what} values differed between files for the same line and feature and were set "
                        "to missing.")
    info = dict(parts[0][2])
    info["files"] = [p[2] for p in parts]
    return samples, out, info, warnings


# ------------------------------------------------------------------ expression scale
def _finite(values):
    v = np.asarray(values, float)
    return v[np.isfinite(v)]


def scale_candidates(species):
    """Expression scales that can be converted to the scale of the training data, with the conversion.
    Maize models use log1p(TPM) (natural log); RIPR models use log2(RPKM + 1)."""
    if species == "maize":
        return {"TPM": lambda x: np.log1p(x), "log1p TPM": lambda x: x, "log2(TPM+1)": lambda x: x * np.log(2.0),
                "log2TPM": lambda x: np.logaddexp(0.0, x * np.log(2.0))}
    return {"RPKM": lambda x: np.log2(x + 1.0), "log2(RPKM+1)": lambda x: x, "ln(RPKM+1)": lambda x: x / np.log(2.0),
            "log10(RPKM+1)": lambda x: x * np.log2(10.0), "log2RPKM": lambda x: np.logaddexp2(0.0, x)}


SCALE_ALIASES = {"tpm": "TPM", "log1ptpm": "log1p TPM", "ln(tpm+1)": "log1p TPM", "log(tpm+1)": "log1p TPM",
                 "log2(tpm+1)": "log2(TPM+1)", "log2tpm+1": "log2(TPM+1)", "log2p1tpm": "log2(TPM+1)",
                 "log2tpm": "log2TPM", "log2(tpm)": "log2TPM",
                 "rpkm": "RPKM", "fpkm": "FPKM", "log2(rpkm+1)": "log2(RPKM+1)", "log2rpkm+1": "log2(RPKM+1)",
                 "log2(fpkm+1)": "log2(RPKM+1)", "log2fpkm+1": "log2(RPKM+1)", "ln(rpkm+1)": "ln(RPKM+1)",
                 "log10(rpkm+1)": "log10(RPKM+1)", "log2rpkm": "log2RPKM", "log2(rpkm)": "log2RPKM",
                 "log2fpkm": "log2RPKM", "counts": "counts", "count": "counts", "rawcounts": "counts", "raw_counts": "counts"}


def normal_scale(name):
    if not name:
        return None
    key = str(name).strip().lower().replace(" ", "").replace("_", "")
    return SCALE_ALIASES.get(key, SCALE_ALIASES.get(str(name).strip().lower(), str(name).strip()))


def detect_scale(values, species, train_mean, train_sd):
    """Find the scale of an expression matrix (lines x model features, NaN where absent).

    Integer values of 30 and above are read counts; values above 50 are on a linear scale (TPM for maize, RPKM for
    canola); values below 0 are on a log scale without a pseudocount (log2 TPM or log2 RPKM); other values are on a
    log scale with a pseudocount of 1, whose base (e, 2 or 10) is the one that brings the values closest to the
    training lines (median |z| over the expressed features, with the training mean and standard deviation of each
    feature). Returns dict(scale, certain, evidence, scores)."""
    v = _finite(values)
    if not v.size:
        raise InputError("The expression table has no values for the model genes.")
    if v.min() >= 0 and v.max() >= 30 and np.all(np.equal(v, np.round(v))):
        return dict(scale="counts", certain=True, evidence="all values are non-negative integers (read counts)", scores={})
    maize = species == "maize"
    if v.min() < 0:
        group, why = ["log2TPM" if maize else "log2RPKM"], "values below 0: log scale without a pseudocount"
    elif v.max() > 50:
        group, why = ["TPM" if maize else "RPKM"], f"largest value {v.max():.4g}: linear scale"
    else:
        group = ["log1p TPM", "log2(TPM+1)"] if maize else ["log2(RPKM+1)", "ln(RPKM+1)", "log10(RPKM+1)"]
        why = f"values between 0 and {v.max():.3g}: log scale with a pseudocount of 1"
    x = np.asarray(values, float)
    mean, sd = np.asarray(train_mean, float), np.asarray(train_sd, float)
    expressed = np.isfinite(mean) & (sd > 0) & (mean >= np.nanmedian(mean))
    ok = np.isfinite(x) & expressed[None, :]
    candidates = scale_candidates(species)
    scores = {}
    with np.errstate(all="ignore"):
        for name in group:
            z = np.abs((candidates[name](x) - mean[None, :]) / sd[None, :])
            z = z[ok & np.isfinite(z)]
            if z.size:
                scores[name] = float(np.median(z))
    if not scores:
        raise InputError("The expression values match no expressed model gene; the scale could not be determined.")
    ranked = sorted(scores, key=scores.get)
    best = ranked[0]
    second = scores[ranked[1]] if len(ranked) > 1 else np.inf
    certain = len(ranked) == 1 or second >= 1.3 * scores[best]
    evidence = why + "; median |z| of the expressed genes against the training lines: " + \
        ", ".join(f"{k} {scores[k]:.2f}" for k in ranked)
    return dict(scale=best, certain=bool(certain), evidence=evidence, scores=scores)


# ------------------------------------------------------------------ canola RIPR genotypes
_BASES = {"A": {"A"}, "C": {"C"}, "G": {"G"}, "T": {"T"}, "R": {"A", "G"}, "Y": {"C", "T"}, "S": {"C", "G"},
          "W": {"A", "T"}, "K": {"G", "T"}, "M": {"A", "C"}}


@lru_cache(maxsize=1)
def ripr_snps() -> dict:
    """The 353,955 RIPR SNPs in model order. An identifier gene:position:base names the reference base of the gene model
    at that position; the training genotypes count the non-reference alleles (0, 1, 2)."""
    from . import multispecies as ms
    ids = [str(x) for x in ms.model_feature_ids("RIPR_leaf")["G"]]
    gene, pos, ref = [], [], []
    for x in ids:
        g, p, b = x.rsplit(":", 2)
        gene.append(g)
        pos.append(int(p))
        ref.append(b.upper())
    index = {(g, p): i for i, (g, p) in enumerate(zip(gene, pos))}
    return dict(ids=np.array(ids), gene=gene, pos=np.array(pos), ref=np.array(ref), index=index)


def _ripr_call(call, ref):
    """Dosage of a nucleotide call (A, C, G, T or an IUPAC heterozygote such as R, or two letters such as A/G)
    relative to the reference base: 0 reference homozygote, 1 heterozygote, 2 non-reference homozygote."""
    text = re.sub(r"[/|]", "", str(call)).strip().upper()
    if text in _MISSING or not text:
        return np.nan
    if len(text) == 2 and text[0] in "ACGT" and text[1] in "ACGT":
        bases = set(text)
        if len(bases) == 1:
            text = text[0]
        else:
            text = next((k for k, v in _BASES.items() if v == bases), "")
    bases = _BASES.get(text)
    if bases is None:
        return None
    if bases == {ref}:
        return 0.0
    if len(bases) == 2:
        return 1.0 if ref in bases else None
    return 2.0


def _ripr_vcf(path, sites):
    samples, G, stats = None, None, _new_stats()
    used = np.zeros(len(sites["ref"]), bool)
    with _open_text(path) as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = line.rstrip("\r\n").split("\t")[9:]
                if not samples or len(samples) != len(set(samples)):
                    raise InputError("The VCF has no sample columns or duplicate sample names.")
                G = np.full((len(sites["ref"]), len(samples)), np.nan, np.float32)
                continue
            if not line.strip():
                continue
            if samples is None:
                raise InputError("The VCF is missing the #CHROM header line.")
            stats["records_read"] += 1
            fields = line.rstrip("\r\n").split("\t")
            try:
                k = sites["index"].get((fields[0], int(fields[1])))
            except ValueError:
                continue
            if k is None and fields[2] in sites.get("id_index", {}):
                k = sites["id_index"][fields[2]]
            if k is None:
                continue
            r = fields[3].upper()
            if len(r) != 1:
                stats["not_snp"] += 1
                continue
            if r != sites["ref"][k]:
                stats["allele_mismatch"] += 1
                continue
            if used[k]:
                stats["duplicate"] += 1
                continue
            alleles = [r] + [a.upper() for a in fields[4].split(",")]
            contrib = [0.0 if a == r else 1.0 if len(a) == 1 and a in "ACGT" else None for a in alleles]
            fmt = fields[8].split(":")
            if "GT" not in fmt:
                raise InputError("The VCF FORMAT column has no GT field.")
            gi = fmt.index("GT")
            row = np.array([_gt_value((e.split(":") + ["."] * (gi + 1))[gi], contrib, stats) for e in fields[9:]],
                           np.float32)
            G[k] = row
            used[k] = True
            stats["sites_matched"] += 1
    if samples is None:
        raise InputError("The VCF is missing the #CHROM header line.")
    return samples, G.T.astype(float), stats


def ripr_genotypes(path):
    """Genotype file -> (samples, n x 353,955 dosage, info, warnings) for the RIPR canola models: a VCF called on the
    RIPR gene models (CHROM = gene, POS = position in the gene model, REF = the base in the identifier) or a table whose
    rows or columns carry the identifiers gene:position:base, with 0/1/2 or nucleotide calls."""
    sites = ripr_snps()
    sites.setdefault("id_index", {x: i for i, x in enumerate(sites["ids"])})
    path = Path(path)
    warnings = ["RIPR genotypes count the non-reference alleles at the RIPR SNPs and must be called from leaf mRNA-seq "
                "reads on the RIPR gene models; genotypes from arrays or genome resequencing are not valid for these models."]
    if path.name.lower().endswith(VCF_SUFFIXES):
        samples, G, stats = _ripr_vcf(path, sites)
        fmt = "VCF"
        if stats["allele_mismatch"]:
            warnings.append(f"{stats['allele_mismatch']} records at RIPR SNP positions had another reference base than the "
                            "SNP identifier and were treated as missing.")
    else:
        samples, G, stats = read_table_by_ids(path, sites["ids"], "genotype",
                                              allow_calls=lambda v, k: _ripr_call(v, sites["ref"][k]))
        stats["sites_matched"] = stats["features_matched"]
        fmt = "table"
    finite = G[np.isfinite(G)]
    if finite.size and not np.isin(finite, [0, 1, 2]).all():
        raise InputError("RIPR genotypes must be 0, 1 or 2 copies of the non-reference allele (or nucleotide calls).")
    info = dict(format=fmt, **{k: int(v) for k, v in stats.items() if isinstance(v, (int, np.integer))},
                orientation=stats.get("orientation"))
    return list(map(str, samples)), G, info, warnings
