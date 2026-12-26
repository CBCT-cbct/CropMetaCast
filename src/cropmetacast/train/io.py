"""Input files of cropmetacast.train.

Genotypes (all lines: training lines and lines to predict), lines x markers:
  VCF / VCF.gz, HapMap and PLINK (.bed/.bim/.fam or .raw) through cropmetacast.inspector.read_input
  (biallelic SNPs, dosage of the ALT / A1 allele); CSV / TSV / TXT / XLSX tables (first column line
  IDs, one column per marker; 0/1/2 dosage, or -1/0/1 with genotype_coding="-1/0/1"); NPZ with a
  matrix G (lines x markers), line IDs (ids, sample_ids or line_ids) and optionally marker IDs
  (marker_names or G_ids), stored without object arrays.
Metabolites, lines x metabolites: CSV / TSV / TXT / XLSX (first column line IDs) or NPZ (Y, ids,
  metabolites). Empty cells are missing values. Lines with no value at all are the lines to predict.
Transcriptome (optional), lines x transcripts, same formats (NPZ key T); values on the scale to model
  (for example log2(TPM + 1)).
Tables are read with the fast wide-table reader of the core (cropmetacast.readers: the whole block is parsed
at once, so a table with 100,000 columns takes seconds); VCF, PLINK and HapMap go through
cropmetacast.inspector.read_input. The contract is the TrainingData object below.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import expectation as E


class TrainInputError(ValueError):
    pass


@dataclass
class TrainingData:
    ids: list
    G: np.ndarray
    marker_ids: list
    Y: np.ndarray
    metabolites: list
    train_pos: np.ndarray
    new_pos: np.ndarray
    T: np.ndarray | None = None
    gene_ids: list | None = None
    info: dict = field(default_factory=dict)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _strings(z, *keys):
    for k in keys:
        if k in z.files:
            return [str(x) for x in np.asarray(z[k]).ravel()]
    return None


def _read_npz(path, matrix_keys, name_keys):
    try:
        with np.load(path, allow_pickle=False) as z:
            key = next((k for k in matrix_keys if k in z.files), None)
            if key is None:
                raise TrainInputError(f"{Path(path).name}: NPZ needs one of {matrix_keys}.")
            values = np.asarray(z[key], float)
            ids = _strings(z, "ids", "sample_ids", "line_ids", "samples")
            names = _strings(z, *name_keys)
    except ValueError as exc:
        if isinstance(exc, TrainInputError):
            raise
        raise TrainInputError(f"{Path(path).name}: NPZ contains object arrays; save identifiers as fixed-length strings "
                              "(numpy 'U' dtype).") from exc
    if ids is None:
        raise TrainInputError(f"{Path(path).name}: NPZ needs line IDs (ids, sample_ids or line_ids).")
    if names is None:
        names = [f"F{i + 1}" for i in range(values.shape[1])]
    return ids, names, values


def _read_text_table(path, transpose=False):
    """(row IDs, column names, values) of a CSV/TSV/TXT(.gz)/XLSX table with IDs in the first column, read with the
    core reader (readers._read_frame and readers._numeric_block). Missing-value codes (empty, NA, NaN, '.', '-', ...)
    become NaN; any other text is an error. Completely empty rows and columns are dropped."""
    from ..inspector import InputError
    from ..readers import _MISSING, _numeric_block, _read_frame
    path = Path(path)
    if path.suffix.lower() == ".xls":
        raise TrainInputError(f"{path.name}: save the table as XLSX, CSV or TSV.")
    try:
        frame = _read_frame(path)
    except InputError as exc:
        raise TrainInputError(f"{path.name}: {exc}") from exc
    if frame.shape[1] < 2:
        raise TrainInputError(f"{path.name}: the table needs line IDs in the first column and at least one data column.")
    first = frame.iloc[:, 0]
    body = frame.iloc[:, 1:]
    values, bad = _numeric_block(body)
    if bad:
        for j in range(body.shape[1]):
            if _numeric_block(body.iloc[:, [j]])[1]:
                raise TrainInputError(f"{path.name}: non-numeric values in column {body.columns[j]}.")
    labels = first.astype(object).where(first.notna(), "").astype(str).str.strip()
    empty_label = labels.isin(["", "nan", "NaN"]).to_numpy() | labels.str.upper().isin(_MISSING).to_numpy()
    keep_rows = ~(empty_label & np.isnan(values).all(axis=1))
    keep_cols = ~np.isnan(values[keep_rows]).all(axis=0)
    values = values[np.ix_(keep_rows, keep_cols)]
    ids = labels[keep_rows].tolist()
    names = [str(c).strip() for c, k in zip(body.columns, keep_cols) if k]
    if transpose:
        return names, ids, values.T.copy()
    return ids, names, values


def _check_unique(ids, names, what):
    if len(set(ids)) != len(ids):
        dup = pd.Series(ids)[pd.Series(ids).duplicated()].tolist()[:5]
        raise TrainInputError(f"{what}: duplicate line IDs, for example {dup}.")
    if len(set(names)) != len(names):
        raise TrainInputError(f"{what}: duplicate column names.")


def read_genotypes(path, genotype_coding="0/1/2", orientation="lines_by_markers"):
    """Returns (line IDs, marker IDs, dosage matrix lines x markers, metadata)."""
    path = Path(path)
    name = path.name.lower()
    meta = dict(file=path.name, sha256=sha256(path))
    if name.endswith((".vcf", ".vcf.gz", ".hmp", ".hmp.txt", ".hmp.gz", ".hapmap", ".hapmap.gz", ".bed", ".bim", ".fam", ".raw")):
        from ..inspector import InputError, read_input
        try:
            data = read_input(path)
        except InputError as exc:
            raise TrainInputError(f"{path.name}: {exc}") from exc
        ids, markers, G = list(data.samples), list(data.features), np.asarray(data.values, float)
        meta["format"] = data.metadata.get("format")
        if data.metadata.get("genotype_coding") == "nucleotides" and "nucleotide_calls" in data.metadata:
            raise TrainInputError("Nucleotide genotype tables are not supported by train; supply 0/1/2 dosage.")
        ref, alt = data.metadata.get("ref"), data.metadata.get("alt")
        if ref is not None and alt is not None and len(ref) == len(markers) == len(alt):
            meta["alleles"] = ([str(x) for x in ref], [str(x) for x in alt])    # dosage counts alt
    elif name.endswith(".npz"):
        ids, markers, G = _read_npz(path, ("G", "G_raw", "values"), ("marker_names", "G_ids", "markers", "feature_ids"))
        meta["format"] = "npz"
    else:
        ids, markers, G = _read_text_table(path, transpose=(orientation == "markers_by_lines"))
        meta["format"] = path.suffix.lower().lstrip(".")
    _check_unique(ids, markers, "Genotypes")
    if genotype_coding == "-1/0/1":
        G = G + 1
    finite = G[np.isfinite(G)]
    if finite.size and (finite.min() < 0 or finite.max() > 2):
        raise TrainInputError("Genotypes must be allele dosages between 0 and 2 (use genotype_coding='-1/0/1' for -1/0/1).")
    meta["genotype_coding"] = genotype_coding
    return ids, markers, G, meta


def read_table(path, what, matrix_keys=("Y", "values", "M"), name_keys=("metabolites", "targets", "feature_ids", "names")):
    path = Path(path)
    if path.name.lower().endswith(".npz"):
        ids, names, X = _read_npz(path, matrix_keys, name_keys)
    else:
        ids, names, X = _read_text_table(path)
    _check_unique(ids, names, what)
    if np.isinf(X).any():
        raise TrainInputError(f"{what}: infinite values.")
    return ids, names, X, dict(file=path.name, sha256=sha256(path))


def _npz_value_type(path):
    """Scale of an expression NPZ written by cropmetacast.prepare (key value_type), if any."""
    if not str(path).lower().endswith(".npz"):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            return str(z["value_type"]) if "value_type" in z.files else None
    except (OSError, ValueError):
        return None


def transform_metabolites(Y, how):
    if how in (None, "none"):
        return Y
    if how == "log2":
        if np.nanmin(Y) <= 0:
            raise TrainInputError("log2 needs positive metabolite values; use 'log2p1' (log2(x + 1)) or transform beforehand.")
        return np.log2(Y)
    if how == "log2p1":
        if np.nanmin(Y) < 0:
            raise TrainInputError("log2p1 needs non-negative metabolite values.")
        return np.log2(Y + 1.0)
    raise TrainInputError("metabolite_transform must be none, log2 or log2p1.")


def assemble(genotypes, metabolites, transcriptome=None, genotype_coding="0/1/2", genotype_orientation="lines_by_markers",
             metabolite_transform="none", call_min=E.CALL_RATE_MIN, maf_min=E.MAF_MIN, species="", tissue="",
             dataset="trained", log=print):
    """Read and align the inputs. Lines are those with genotypes (and transcriptomes, when given);
    metabolite rows without genotypes are reported and ignored."""
    gid, markers, G, gmeta = read_genotypes(genotypes, genotype_coding, genotype_orientation)
    alleles = gmeta.pop("alleles", None)
    mid, mnames, M, mmeta = read_table(metabolites, "Metabolites")
    M = transform_metabolites(M, metabolite_transform)
    info = dict(dataset=dataset, species=species, tissue=tissue, genotypes=gmeta, metabolites=mmeta,
                metabolite_transform=metabolite_transform)
    lines = list(gid)
    T = tid = tnames = None
    if transcriptome is not None:
        tid, tnames, T, tmeta = read_table(transcriptome, "Transcriptome", ("T", "values", "X"),
                                           ("gene_names", "transcript_ids", "T_ids", "feature_ids", "names"))
        info["transcriptome"] = tmeta
        scale = _npz_value_type(transcriptome)
        if scale:
            info["expression_scale"] = scale
        tset = set(tid)
        no_t = [x for x in lines if x not in tset]
        if no_t:
            info["lines_without_transcriptome"] = no_t
            log(f"{len(no_t)} genotyped lines have no transcriptome and are left out (G+T analysis).")
        lines = [x for x in lines if x in tset]
    gpos = {x: i for i, x in enumerate(gid)}
    G = G[[gpos[x] for x in lines]]
    mset = {x: i for i, x in enumerate(mid)}
    info["metabolite_lines_without_genotype"] = [x for x in mid if x not in gpos]
    if info["metabolite_lines_without_genotype"]:
        log(f"{len(info['metabolite_lines_without_genotype'])} metabolite lines have no genotype (or transcriptome) and are ignored.")
    Y = np.full((len(lines), len(mnames)), np.nan)
    for i, x in enumerate(lines):
        if x in mset:
            Y[i] = M[mset[x]]
    if T is not None:
        tpos = {x: i for i, x in enumerate(tid)}
        T = T[[tpos[x] for x in lines]]
        if np.isnan(T).any():
            info["transcriptome_missing_values"] = int(np.isnan(T).sum())
    keep, qc = E.marker_qc(G, call_min, maf_min)
    info["marker_qc"] = qc
    G = G[:, keep]
    markers = [m for m, k in zip(markers, keep) if k]
    if alleles is not None:
        info["marker_alleles"] = ([a for a, k in zip(alleles[0], keep) if k], [a for a, k in zip(alleles[1], keep) if k])
    if G.shape[1] < 10:
        raise TrainInputError(f"Only {G.shape[1]} markers pass quality control (call rate >= {call_min}, MAF >= {maf_min}).")
    has_value = np.isfinite(Y).any(axis=1)
    train_pos, new_pos = np.flatnonzero(has_value), np.flatnonzero(~has_value)
    if len(train_pos) < 30:
        raise TrainInputError(f"Only {len(train_pos)} lines have metabolite values; at least 30 are needed for 5-fold nested cross-validation.")
    return TrainingData(ids=lines, G=G, marker_ids=markers, Y=Y, metabolites=mnames, train_pos=train_pos,
                        new_pos=new_pos, T=T, gene_ids=tnames, info=info)
