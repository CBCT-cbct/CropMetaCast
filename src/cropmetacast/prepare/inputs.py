"""Turn what the user gives (directory, sample sheet, files, run or project accessions) into a list of samples."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from ._util import PrepareError, log
from .download import ena_runs, is_accession, is_run_accession

FASTQ_RE = re.compile(r"\.(fastq|fq)(\.gz|\.bz2)?$", re.I)
BAM_RE = re.compile(r"\.(bam|cram)$", re.I)
FASTA_RE = re.compile(r"\.(fa|fasta|fna|fas)(\.gz|\.bgz)?$", re.I)
VCF_RE = re.compile(r"\.(vcf|vcf\.gz|vcf\.bgz|bcf)$", re.I)
MATRIX_RE = re.compile(r"\.(csv|tsv|txt|xlsx|npz)(\.gz)?$", re.I)
MATE_RE = re.compile(r"^(?P<stem>.+?)(?:[._-](?:R|read)?(?P<mate>[12]))(?P<lane>[._-]\d{3})?\.(?:fastq|fq)(?:\.gz|\.bz2)?$", re.I)
LANE_RE = re.compile(r"_S\d+(_L\d{3})?$")


@dataclass
class Unit:
    kind: str                     # fastq, bam, cram, assembly, accession
    files: tuple = ()             # local files (1 or 2 FASTQ, one BAM/CRAM/FASTA)
    accession: str | None = None  # run accession for kind == accession
    meta: dict = field(default_factory=dict)


@dataclass
class Sample:
    name: str
    units: list

    @property
    def kinds(self):
        return {u.kind for u in self.units}


@dataclass
class Parsed:
    samples: list
    passthrough: Path | None = None   # a processed file (VCF, matrix) to hand on unchanged
    source: str = ""


def safe_name(name: str) -> str:
    name = re.sub(r"[^\w.\-]+", "_", str(name).strip())
    return name or "sample"


def _file_kind(path: Path, purpose: str) -> str | None:
    n = path.name
    if FASTQ_RE.search(n):
        return "fastq"
    if BAM_RE.search(n):
        return n.lower().rsplit(".", 1)[-1]
    if VCF_RE.search(n):
        return "vcf"
    if n.lower() in ("abundance.tsv", "abundance.h5"):
        return "abundance"
    if FASTA_RE.search(n):
        return "assembly"
    if MATRIX_RE.search(n):
        return "matrix"
    return None


def _pair_fastqs(files: list[Path]) -> list[Sample]:
    groups: dict[str, dict] = {}
    singles = []
    for f in sorted(files):
        m = MATE_RE.match(f.name)
        if m:
            stem = LANE_RE.sub("", m.group("stem"))
            key = (stem, m.group("lane") or "", str(f.parent))
            groups.setdefault(key, {})[m.group("mate")] = f
        else:
            singles.append(f)
    by_sample: dict[str, list] = {}
    for (stem, lane, _), mates in sorted(groups.items()):
        if set(mates) == {"1", "2"}:
            by_sample.setdefault(stem, []).append(Unit("fastq", (mates["1"], mates["2"])))
        else:
            for f in mates.values():
                by_sample.setdefault(stem, []).append(Unit("fastq", (f,)))
    for f in singles:
        stem = FASTQ_RE.sub("", f.name)
        by_sample.setdefault(LANE_RE.sub("", stem), []).append(Unit("fastq", (f,)))
    return [Sample(safe_name(k), v) for k, v in by_sample.items()]


def _expand_accession(acc: str, name: str | None, name_by: str, cache_dir) -> list[Sample]:
    acc = acc.strip()
    if is_run_accession(acc):
        return [Sample(safe_name(name or acc), [Unit("accession", accession=acc.upper())])]
    rows = ena_runs(acc, cache_dir)
    log.info("%s expands to %d runs", acc, len(rows))
    out: dict[str, list] = {}
    for r in rows:
        key = name or (r.get(name_by) or r["run_accession"])
        out.setdefault(safe_name(key), []).append(Unit("accession", accession=r["run_accession"], meta=r))
    return [Sample(k, v) for k, v in out.items()]


def _merge(samples: list[Sample]) -> list[Sample]:
    merged: dict[str, Sample] = {}
    for s in samples:
        if s.name in merged:
            merged[s.name].units.extend(s.units)
        else:
            merged[s.name] = Sample(s.name, list(s.units))
    for s in merged.values():
        kinds = s.kinds - {"accession"}
        if len(kinds) > 1 or (kinds - {"fastq"} and len(s.units) > 1):
            raise PrepareError(f"Sample {s.name} mixes input types ({', '.join(sorted(s.kinds))}); "
                               "give one BAM/CRAM/FASTA per sample, or reads (FASTQ/accessions) only.")
    return list(merged.values())


def _looks_like_sheet(rows: list[list[str]], base: Path) -> bool:
    if not rows:
        return False
    body = rows[1:] if rows and rows[0] and rows[0][0].lower() in ("sample", "sample_id", "name", "id", "line") else rows
    if not body or min(len(r) for r in body) < 2:
        return False
    def ok(v):
        v = v.strip()
        return bool(v) and (is_accession(v) or (base / v).exists() or Path(v).expanduser().exists())
    return all(ok(r[1]) for r in body[:50])


def _read_sheet(path: Path, name_by: str, cache_dir) -> list[Sample]:
    text = path.read_text(encoding="utf-8-sig")
    dialect = "\t" if "\t" in text.splitlines()[0] else ","
    rows = [r for r in csv.reader(text.splitlines(), delimiter=dialect) if r and not r[0].startswith("#")]
    header = [c.strip().lower() for c in rows[0]]
    if header and header[0] in ("sample", "sample_id", "name", "id", "line"):
        rows = rows[1:]
    samples = []
    for r in rows:
        r = [c.strip() for c in r if c.strip()]
        if len(r) < 2:
            raise PrepareError(f"Sample sheet row needs a sample name and at least one file or accession: {r}")
        name, values = r[0], r[1:]
        if all(is_accession(v) for v in values):
            for v in values:
                samples.extend(_expand_accession(v, name, name_by, cache_dir))
            continue
        files = []
        for v in values:
            p = Path(v).expanduser()
            p = p if p.is_absolute() else (path.parent / p)
            if not p.exists():
                raise PrepareError(f"File listed for sample {name} not found: {v}")
            files.append(p.resolve())
        kinds = {_file_kind(f, "genotype") for f in files}
        if kinds == {"fastq"}:
            if len(files) > 2:
                raise PrepareError(f"Sample {name}: give one row per FASTQ pair (row has {len(files)} files).")
            samples.append(Sample(safe_name(name), [Unit("fastq", tuple(files))]))
        elif len(files) == 1 and kinds <= {"bam", "cram", "assembly", "abundance"}:
            samples.append(Sample(safe_name(name), [Unit(kinds.pop(), tuple(files))]))
        else:
            raise PrepareError(f"Sample {name}: unsupported file combination {[f.name for f in files]}.")
    return samples


def parse_inputs(spec, purpose: str = "genotype", name_by: str = "sample_alias", cache_dir=None) -> Parsed:
    """Samples from a directory, a sample sheet (TSV/CSV), files, or accessions (runs, samples, projects)."""
    if spec is None:
        return Parsed([], None, "")
    items = list(spec) if isinstance(spec, (list, tuple)) else [spec]
    tokens = []
    for item in items:
        s = str(item).strip()
        if not Path(s).expanduser().exists() and re.search(r"[,\s]", s):
            tokens.extend(t for t in re.split(r"[,\s]+", s) if t)
        else:
            tokens.append(s)
    samples: list[Sample] = []
    loose_fastq: list[Path] = []
    passthrough = None
    for tok in tokens:
        p = Path(tok).expanduser()
        if not p.exists():
            if is_accession(tok):
                samples.extend(_expand_accession(tok, None, name_by, cache_dir))
                continue
            raise PrepareError(f"Input not found and not a run/project accession: {tok}")
        p = p.resolve()
        if p.is_dir():
            files = [f for f in sorted(p.iterdir()) if f.is_file()]
            kinds = {f: _file_kind(f, purpose) for f in files}
            vcfs = [f for f, k in kinds.items() if k == "vcf"]
            if vcfs and purpose == "genotype" and not any(k in ("fastq", "bam", "cram", "assembly") for k in kinds.values()):
                if len(vcfs) > 1:
                    raise PrepareError(f"{p} holds several VCF files; give the one to use.")
                passthrough = vcfs[0]
                continue
            abund = [f for f in sorted(p.rglob("abundance.tsv"))] if purpose == "expression" else []
            if abund and not any(k == "fastq" for k in kinds.values()):
                samples.extend(Sample(safe_name(a.parent.name), [Unit("abundance", (a,))]) for a in abund)
                continue
            loose_fastq.extend(f for f, k in kinds.items() if k == "fastq")
            for f, k in kinds.items():
                if k in ("bam", "cram"):
                    samples.append(Sample(safe_name(re.sub(r"\.(bam|cram)$", "", f.name, flags=re.I)), [Unit(k, (f,))]))
                elif k == "assembly" and purpose == "genotype":
                    samples.append(Sample(safe_name(FASTA_RE.sub("", f.name)), [Unit("assembly", (f,))]))
            continue
        kind = _file_kind(p, purpose)
        if kind == "vcf":
            passthrough = p
        elif kind == "fastq":
            loose_fastq.append(p)
        elif kind in ("bam", "cram"):
            samples.append(Sample(safe_name(re.sub(r"\.(bam|cram)$", "", p.name, flags=re.I)), [Unit(kind, (p,))]))
        elif kind == "assembly":
            if purpose != "genotype":
                raise PrepareError(f"{p.name}: a FASTA file is not an expression input.")
            samples.append(Sample(safe_name(FASTA_RE.sub("", p.name)), [Unit("assembly", (p,))]))
        elif kind == "abundance":
            samples.append(Sample(safe_name(p.parent.name), [Unit("abundance", (p,))]))
        elif kind == "matrix":
            rows = []
            if p.suffix.lower() in (".tsv", ".txt", ".csv"):
                with open(p, encoding="utf-8-sig", errors="replace") as fh:
                    for i, line in enumerate(fh):
                        if i > 60:
                            break
                        if line.strip() and not line.startswith("#"):
                            rows.append(re.split(r"\t|,", line.rstrip("\r\n")))
            if rows and all(len(r) == 1 for r in rows) and all(is_accession(r[0]) for r in rows if r[0].lower() not in ("run", "accession")):
                for r in rows:
                    if r[0].lower() not in ("run", "accession"):
                        samples.extend(_expand_accession(r[0], None, name_by, cache_dir))
            elif _looks_like_sheet(rows, p.parent):
                samples.extend(_read_sheet(p, name_by, cache_dir))
            else:
                passthrough = p
        else:
            raise PrepareError(f"Unsupported input file type: {p.name}")
    if loose_fastq:
        samples.extend(_pair_fastqs(loose_fastq))
    if passthrough is not None and samples:
        raise PrepareError("Give either a processed file (VCF or matrix) or raw inputs, not both in one input.")
    return Parsed(_merge(samples), passthrough, ", ".join(tokens))
