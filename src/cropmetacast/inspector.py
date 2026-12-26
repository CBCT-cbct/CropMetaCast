"""Offline, conservative file recognition. Uploaded NPZ files never enable pickle."""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


class InputError(ValueError):
    """A safe, user-facing Chinese input failure."""


@dataclass
class InputData:
    samples: list[str]
    features: list[str]
    values: np.ndarray
    layer: str
    metadata: dict = field(default_factory=dict)
    extra_layers: dict = field(default_factory=dict)


NAMESPACES = [
    (r"^Zm00001eb\d+", "B73_v5", "Zea mays"),
    (r"^Zm00001d\d+", "B73_v4", "Zea mays"),
    (r"^(GRMZM2G\d+|AC\d+\.\d+_FG\d+)", "B73_v3", "Zea mays"),
    (r"^(LOC_Os\d+g\d+|Os\d{2}g\d+)", "rice", "Oryza sativa"),
    (r"^Sobic\.\d+G\d+", "sorghum", "Sorghum bicolor"),
    (r"^Solyc\d+g\d+", "tomato", "Solanum lycopersicum"),
    (r"^TraesCS\w+", "wheat", "Triticum aestivum"),
    (r"^AT[1-5CM]G\d+", "arabidopsis", "Arabidopsis thaliana"),
    (r"^(?:chr)?\d+[_:]\d+(?:[_:]\w+)?$", "marker_position", "unknown"),
]


def namespace(ids):
    ids = [str(x) for x in ids]
    counts = {name: sum(bool(re.match(pattern, x, re.I)) for x in ids)
              for pattern, name, _ in NAMESPACES}
    best = max(counts, key=counts.get) if counts else "unknown"
    if not ids or counts.get(best, 0) < len(ids) * 0.5:
        return "unknown", "unknown", counts
    species = next(species for _, name, species in NAMESPACES if name == best)
    return best, species, counts


def _metadata_text(lines):
    meta = {}
    for line in lines:
        text = line.lstrip("# ").strip()
        if "=" in text:
            key, value = text.split("=", 1)
            meta[key.strip()] = value.strip()
    return meta


def _validate(data):
    if not data.samples:
        raise InputError("The file has no samples.")
    if len(data.samples) != len(set(data.samples)):
        raise InputError("Duplicate sample IDs; cannot determine a one-to-one correspondence.")
    if data.layer != "panel_ids" and not data.features:
        raise InputError("The file has no recognizable features.")
    if len(data.features) != len(set(data.features)):
        raise InputError("Duplicate feature IDs; please resolve duplicates according to clear project rules first.")
    if data.values.shape != (len(data.samples), len(data.features)):
        raise InputError("Data matrix dimensions do not match the sample and feature IDs.")
    if data.values.size and np.isinf(data.values).any():
        raise InputError("Values contain positive/negative infinity and cannot be used for prediction.")
    return data


def _npz(path):
    with zipfile.ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > 800_000_000:
            raise InputError("Decompressed NPZ exceeds the local memory budget; please submit fewer samples in batches.")
    with np.load(path, allow_pickle=False) as z:
        def strings(*keys):
            for key in keys:
                if key in z:
                    return [str(x) for x in z[key].ravel()]
            return []
        samples = strings("sample_ids", "samples", "ids", "line_ids")
        meta = {"format": "npz", "orientation": "samples_by_features"}
        if "metadata" in z:
            obj = json.loads(str(z["metadata"].item()))
            if not isinstance(obj, dict):
                raise InputError("NPZ metadata must be a JSON object.")
            meta.update(obj)
        for key in ("value_type", "species", "tissue", "assembly", "coordinate_reference", "genotype_coding"):
            if key in z:
                meta[key] = str(z[key].item())
        layers = {}
        for layer in ("T", "G"):
            if layer not in z:
                continue
            features = strings("gene_names", "transcript_ids", "T_ids") if layer == "T" else strings("marker_names", "G_ids")
            if not features:
                features = strings("feature_ids", "features")
            vals = np.asarray(z[layer], dtype=np.float32 if layer == "G" else float)
            lm = dict(meta)
            if layer == "G":
                for key in ("ref", "alt", "alleles", "chrom_pos"):
                    if key in z:
                        lm[key] = z[key].astype(str).tolist()
                if "chrom_pos" in z:
                    positions=np.asarray(z["chrom_pos"])
                    if positions.shape!=(len(features),2):
                        raise InputError("NPZ chrom_pos must have two columns (chromosome, position) with one row per site.")
                    features=[f"{str(c).removeprefix('chr')}_{int(p)}" for c,p in positions]
            if layer == "T" and "lengths" in z:
                lm["lengths"] = np.asarray(z["lengths"], dtype=float).tolist()
            layers[layer] = _validate(InputData(samples, features, vals, layer, lm))
        if layers:
            data = layers.get("T", layers.get("G"))
            data.extra_layers = {key: val for key, val in layers.items() if val is not data}
            return data
        for key in ("values", "X", "data"):
            if key in z:
                features = strings("feature_ids", "features", "gene_names", "marker_names")
                layer = "G" if namespace(features)[0] == "marker_position" else "T"
                return _validate(InputData(samples, features, np.asarray(z[key], dtype=float), layer, meta))
        if samples:
            return _validate(InputData(samples, [], np.empty((len(samples), 0)), "panel_ids", meta))
        raise InputError("NPZ is missing T, G, or a numbered values matrix.")


def _table(df, meta):
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty:
        raise InputError("The file is empty or has no data rows.")
    if len(df.columns) == 1:
        values = df.iloc[:, 0].dropna().astype(str).str.strip().tolist()
        if re.fullmatch(r"MG_\d+", str(df.columns[0])):
            values.insert(0, str(df.columns[0]))
        if values and all(re.fullmatch(r"MG_\d+", v) for v in values):
            meta["orientation"] = "sample_ids_only"
            return _validate(InputData(values, [], np.empty((len(values), 0)), "panel_ids", meta))
        raise InputError("Single-column files must contain CUBIC's MG_ line IDs.")
    # Native kallisto output has feature rows and exactly one TPM/count column.
    lower = {str(c).lower(): c for c in df.columns}
    if "target_id" in lower and "tpm" in lower:
        features = df[lower["target_id"]].astype(str).tolist()
        meta.update(value_type="TPM", orientation="features_by_samples")
        if "length" in lower:
            meta["lengths"] = pd.to_numeric(df[lower["length"]]).tolist()
        return _validate(InputData([meta.get("sample_id", "sample_1")], features,
                                  df[[lower["tpm"]]].to_numpy(float).T, "T", meta))
    index = df.iloc[:, 0].astype(str).str.strip().tolist()
    columns = [str(x).strip() for x in df.columns[1:]]
    row_ns = namespace(index)[0]
    col_ns = namespace(columns)[0]
    body = df.iloc[:, 1:]
    if row_ns != "unknown":
        samples, features = columns, index
        body = body.T
        meta["orientation"] = "features_by_samples"
        ns = row_ns
    elif col_ns != "unknown":
        samples, features = index, columns
        meta["orientation"] = "samples_by_features"
        ns = col_ns
    else:
        samples, features = index, columns
        meta["orientation"] = "samples_by_features_unverified"
        ns = "unknown"
    # cell by cell, in one pass over the whole block (a column-wise apply is slow for tables with many columns)
    cells = pd.Series(body.to_numpy(dtype=object).ravel())
    numeric = pd.to_numeric(cells, errors="coerce").to_numpy(dtype=float).reshape(body.shape)
    missing_tokens = cells.astype(str).str.strip().str.upper().isin(["", "NAN", "NA", "N", ".", "--", "?", "NONE"]).to_numpy().reshape(body.shape)
    invalid = np.isnan(numeric) & ~pd.isna(cells).to_numpy().reshape(body.shape) & ~missing_tokens
    if invalid.any():
        tokens = body.to_numpy().astype(str)
        if ns == "marker_position" and all(re.fullmatch(r"[ACGTN./|\-]{1,3}", x, re.I) for x in tokens.ravel()):
            meta["nucleotide_calls"] = tokens.tolist()
            meta["genotype_coding"] = "nucleotides"
            vals = np.full(tokens.shape, np.nan)
        else:
            raise InputError("The data region contains unexplained non-numeric content; please check the delimiter and header.")
    else:
        vals = numeric
    layer = "G" if ns == "marker_position" else "T"
    return _validate(InputData(samples, features, vals, layer, meta))


def _vcf(path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    samples, markers, rows, ref, alt = [], [], [], [], []
    meta = {"format": "VCF.gz" if path.suffix.lower() == ".gz" else "VCF", "orientation": "features_by_samples", "genotype_coding": "VCF GT"}
    with opener(path, "rt", encoding="utf-8-sig") as fh:
        for line in fh:
            if line.startswith("##reference="):
                meta["coordinate_reference"] = line.strip().split("=", 1)[1]
            if line.startswith("##"):
                continue
            fields = line.rstrip().split("\t")
            if line.startswith("#CHROM"):
                samples = fields[9:]
                continue
            if not line.strip():
                continue
            if len(fields) < 9 or not samples:
                raise InputError("VCF is missing the standard #CHROM header or genotype columns.")
            if "," in fields[4] or len(fields[3]) != 1 or len(fields[4]) != 1:
                continue
            fmt = fields[8].split(":")
            if "GT" not in fmt:
                raise InputError("VCF FORMAT is missing GT.")
            gtidx = fmt.index("GT")
            vals = []
            for entry in fields[9:]:
                parts = entry.split(":")
                gt = re.split(r"[/|]", parts[gtidx] if len(parts) > gtidx else ".")
                if "." in gt:
                    vals.append(np.nan)
                elif len(gt) != 2 or any(x not in ("0", "1") for x in gt):
                    raise InputError("VCF only supports GT encoding for diploid biallelic SNPs.")
                else:
                    vals.append(sum(map(int, gt)))
            markers.append(f"{fields[0].removeprefix('chr')}_{int(fields[1])}")
            if (len(rows)+1)*len(samples)>150_000_000:
                raise InputError("VCF genotype matrix exceeds the memory budget; please batch by sample, or first extract exact sites on a fixed grid.")
            rows.append(np.asarray(vals,np.float32)); ref.append(fields[3]); alt.append(fields[4])
    meta.update(ref=ref, alt=alt)
    return _validate(InputData(samples, markers, np.asarray(rows, np.float32).reshape(-1, len(samples)).T, "G", meta))


def _hapmap(path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as fh:
        header = fh.readline().rstrip().split("\t")
        if len(header) < 12 or header[0].lower() not in ("rs#", "rs"):
            raise InputError("HapMap is missing the standard 11-column annotation header.")
        samples = header[11:]
        markers, rows, ref, alt = [], [], [], []
        for line in fh:
            a = line.rstrip().split("\t")
            alleles = a[1].split("/")
            if len(alleles) != 2 or any(len(x) != 1 for x in alleles):
                continue
            a0, a1 = alleles
            calls = []
            for gt in a[11:]:
                gt = gt.upper()
                calls.append(0 if gt == a0 * 2 else 2 if gt == a1 * 2 else 1 if gt in (a0+a1, a1+a0) else np.nan)
            markers.append(f"{a[2].removeprefix('chr')}_{int(a[3])}")
            if (len(rows)+1)*len(samples)>150_000_000:
                raise InputError("HapMap genotype matrix exceeds the memory budget; please batch by sample, or first extract exact sites on a fixed grid.")
            rows.append(np.asarray(calls,np.float32)); ref.append(a0); alt.append(a1)
    return _validate(InputData(samples, markers, np.asarray(rows, np.float32).reshape(-1, len(samples)).T, "G",
                              {"format": "HapMap", "orientation": "features_by_samples", "genotype_coding": "nucleotides", "ref": ref, "alt": alt}))


def _plink(path):
    if path.suffix.lower() == ".raw":
        df = pd.read_csv(path, sep=r"\s+")
        if not {"IID", "FID"}.issubset(df.columns) or len(df.columns) < 7:
            raise InputError("PLINK .raw is missing FID/IID or dosage columns.")
        markers, alts = [], []
        for col in df.columns[6:]:
            parts = str(col).rsplit("_", 1)
            markers.append(parts[0] if len(parts) == 2 and parts[1] in "ACGT" else str(col))
            alts.append(parts[-1] if len(parts) == 2 and parts[-1] in "ACGT" else "")
        return _validate(InputData(df.IID.astype(str).tolist(), markers, df.iloc[:, 6:].to_numpy(float), "G",
                                  {"format": "PLINK.raw", "orientation": "samples_by_features", "genotype_coding": "0/1/2", "alt": alts}))
    prefix = path.with_suffix("")
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None)
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None)
    if bim.shape[1] != 6 or fam.shape[1] != 6:
        raise InputError("PLINK .bim/.fam must each have 6 columns.")
    n, m = len(fam), len(bim)
    bps = (n + 3) // 4
    raw = prefix.with_suffix(".bed").read_bytes()
    if raw[:3] != b"\x6c\x1b\x01" or len(raw) != 3 + bps * m:
        raise InputError("PLINK .bed is corrupted or not in SNP-major binary format.")
    buf = np.frombuffer(raw, np.uint8, offset=3).reshape(m, bps)
    codes = ((buf[:, :, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3).reshape(m, -1)[:, :n]
    # 00=A1/A1, 01=missing, 10=heterozygous, 11=A2/A2; count A1 as PLINK .raw does.
    vals = np.array([2, np.nan, 1, 0], dtype=np.float32)[codes].T
    markers = [f"{str(c).removeprefix('chr')}_{int(p)}" for c, p in zip(bim[0], bim[3])]
    return _validate(InputData(fam[1].astype(str).tolist(), markers, vals, "G",
                              {"format": "PLINK.bed", "orientation": "features_by_samples", "genotype_coding": "0/1/2", "ref": bim[5].astype(str).tolist(), "alt": bim[4].astype(str).tolist()}))


def read_input(path):
    path = Path(path)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            raise InputError("The file does not exist or is empty.")
        name = path.name.lower()
        if name.endswith(".npz"):
            return _npz(path)
        if name.endswith((".vcf", ".vcf.gz")):
            return _vcf(path)
        if name.endswith((".hmp", ".hmp.txt", ".hmp.gz", ".hapmap", ".hapmap.gz")):
            return _hapmap(path)
        if path.suffix.lower() in (".bed", ".bim", ".fam", ".raw"):
            return _plink(path)
        if name.endswith(".xlsx"):
            with pd.ExcelFile(path) as book:
                skipped=[]
                for sheet in book.sheet_names:
                    df = pd.read_excel(book, sheet_name=sheet)
                    if not df.dropna(how="all").empty:
                        try:
                            return _table(df, {"format": "xlsx", "sheets": book.sheet_names, "selected_sheet": sheet,"skipped_sheets":skipped})
                        except InputError as exc:
                            skipped.append({"sheet":sheet,"reason":str(exc)})
            raise InputError("The workbook has no data sheet.")
        if path.suffix.lower() not in (".csv", ".tsv", ".txt"):
            raise InputError("This file extension is not supported.")
        if path.stat().st_size > 256_000_000:
            raise InputError("Text table exceeds memory budget; please batch by sample or use an indexed NPZ.")
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
            encoding = "UTF-8"
        except UnicodeDecodeError:
            text = raw.decode("gb18030")
            encoding = "GB18030"
        lines = text.splitlines()
        if lines and lines[0].startswith("rs#\t"):
            return _hapmap(path)
        comments = [line for line in lines if line.lstrip().startswith("#")]
        content = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
        if not content.strip():
            raise InputError("File is empty or contains only comments.")
        candidate_lines=[x.strip() for x in content.splitlines() if x.strip()]
        id_headers=("line_id", "sample_id", "sample", "line", "id", "ids", "样本编号", "株系编号")
        id_values=candidate_lines[1:] if candidate_lines and candidate_lines[0].lower() in id_headers else candidate_lines
        id_only=bool(id_values) and all(re.fullmatch(r"MG_\d+",x) for x in id_values)
        try:
            sep = csv.Sniffer().sniff(content[:10000], delimiters=",\t;| ").delimiter
        except csv.Error:
            sep = None
        if sep is None and not id_only:
            try:
                candidate=csv.Sniffer().sniff(content[:10000]).delimiter
                if not candidate.isalnum() and candidate not in "\r\n":
                    rows=[line for line in content.splitlines()[:10] if line.strip()]
                    if candidate not in "_.-" or len({line.count(candidate) for line in rows})==1:
                        sep=candidate
            except csv.Error:
                pass
        if id_only or sep is None and len(content.splitlines()[0].split()) == 1:
            rows = [x.strip() for x in content.splitlines() if x.strip()]
            if rows and rows[0].lower() in id_headers:
                rows = rows[1:]
            df = pd.DataFrame({"sample_id": rows})
        else:
            df = pd.read_csv(io.StringIO(content), sep=r"\s+" if sep == " " else sep, engine="python")
        meta = _metadata_text(comments)
        meta.update(format=path.suffix[1:].lower(), encoding=encoding, delimiter=sep)
        return _table(df, meta)
    except InputError:
        raise
    except Exception as exc:
        # Parser messages can be large or include uploaded content; return only class.
        raise InputError(f"File parsing failed ({type(exc).__name__}); please check format, headers, and accompanying files.") from exc


def value_type(data):
    explicit = str(data.metadata.get("value_type", "")).strip()
    if explicit:
        return explicit, [f"File metadata explicitly declares numeric type: {explicit}."]
    if data.layer == "panel_ids":
        return "panel_lookup", ["Input contains only CUBIC line IDs."]
    if data.layer=="G" and data.metadata.get("genotype_coding"):
        coding=data.metadata["genotype_coding"]
        return coding,[f"Format declares genotype coding as {coding}."]
    finite = data.values[np.isfinite(data.values)]
    if not finite.size:
        return "unknown", ["No valid values; cannot determine numeric type."]
    unique = np.unique(finite)
    if data.layer == "G":
        coding = data.metadata.get("genotype_coding")
        if coding:
            return coding, [f"Format declares genotype coding as {coding}."]
        if np.isin(unique, [0, 1, 2]).all():
            return "0/1/2", ["All valid values belong to 0, 1, 2."]
        if np.isin(unique, [-1, 0, 1]).all():
            return "-1/0/1", ["All valid values belong to -1, 0, 1."]
        return "unknown", ["Cannot determine the coding of the site matrix."]
    sums = np.nansum(data.values, axis=1)
    if (finite >= 0).all() and np.allclose(sums, 1e6, rtol=.03):
        return "TPM", ["Per-sample sums are close to 1000000, supporting TPM; the quantification pipeline still needs verification."]
    if (finite >= 0).all() and np.equal(finite, np.floor(finite)).all():
        return "raw_counts", ["All valid values are non-negative integers, treated as raw count candidates; integers may also be rounded expression values."]
    if (finite >= 0).all() and np.quantile(finite, .99) < 25:
        return "log_scale_unknown", ["The value range is compatible with log-scale expression, but the base and whether +1 was applied cannot be determined from values alone."]
    return "expression_unknown", ["Cannot distinguish TPM, FPKM, and other continuous expression values from numeric values alone; explicit declaration required."]


def inspect_file(path):
    """Return compact JSON, never uploaded arrays or full identifier lists."""
    try:
        data = read_input(path)
        ns, guess, counts = namespace(data.features)
        species = str(data.metadata.get("species", guess))
        typ, evidence = value_type(data)
        reasons, status = [], "OK"
        if species not in ("unknown", "Zea mays", "maize", "玉米"):
            status = "REFUSE"; reasons.append("The currently registered model does not support this species.")
        if ns == "unknown" and data.layer != "panel_ids":
            status = "REFUSE"; reasons.append("Feature ID namespace not recognized; cannot safely match to a model.")
        if typ in ("unknown", "log_scale_unknown", "expression_unknown", "raw_counts"):
            if status != "REFUSE":
                status = "WARN"
            reasons.append("Numeric type requires user confirmation; converting raw counts to TPM requires length.")
        if data.layer == "G":
            if status == "OK":
                status = "WARN"
            reasons.append("Coordinates and allele orientation need to be checked against the reference grid.")
        coverage = None
        if ns == "B73_v5":
            from .conversion import reference_t_ids
            ref = set(x.split("_T")[0] for x in reference_t_ids())
            matched = {x.split("_T")[0] for x in data.features} & ref
            coverage = len(matched) / len(ref)
        if data.layer == "G":
            from .conversion import reference_g_ids
            coverage = len(set(data.features) & set(reference_g_ids())) / len(reference_g_ids())
        evidence.append(f"Identified as {ns} via ID regex; matched {counts.get(ns, 0)} features.")
        if not reasons:
            reasons = ["File is parseable; applicability still requires coverage and distribution checks per model."]
        numeric = data.values[np.isfinite(data.values)]
        return {"status": status, "path": str(Path(path).resolve()), "format": data.metadata.get("format"),
                "orientation": data.metadata.get("orientation"), "n_samples": len(data.samples), "n_features": len(data.features),
                "sample_ids_preview": data.samples[:5], "feature_ids_preview": data.features[:5], "id_namespace": ns,
                "level": "transcript" if any(re.search(r"_T\d+|\.t\d+$", x) for x in data.features) else "gene" if data.layer == "T" else "marker" if data.layer == "G" else "line",
                "layers": [data.layer] + list(data.extra_layers), "species": species, "species_evidence": "file declaration" if "species" in data.metadata else "feature ID regex",
                "value_type": typ, "genotype_coding": typ if data.layer == "G" else None,
                "coordinate_reference": data.metadata.get("coordinate_reference", data.metadata.get("assembly", "not declared")) if data.layer == "G" else None,
                "coverage": None if coverage is None else round(coverage, 6), "missing_fraction": round(float(np.isnan(data.values).mean()), 6) if data.values.size else 0.,
                "value_range": [round(float(numeric.min()), 6), round(float(numeric.max()), 6)] if numeric.size else None,
                "sheets": data.metadata.get("sheets", []), "selected_sheet": data.metadata.get("selected_sheet"),
                "skipped_sheets":data.metadata.get("skipped_sheets",[]),
                "reasons": reasons, "warnings": reasons if status == "WARN" else [], "evidence": evidence}
    except InputError as exc:
        return {"status": "REFUSE", "path": str(path), "reasons": [str(exc)], "warnings": [], "evidence": ["Failed to read or validate structure."]}
