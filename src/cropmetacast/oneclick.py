"""One-command prediction: from genotype data (and, optionally, expression data) of any number of lines to the
predictions of every metabolite model that the supplied data allow, with 90% intervals, cross-validated accuracies and
a check of every line, written as one Excel workbook and the same tables as CSV.

    cropmetacast predict --species rice --genotype my.vcf.gz --out results/
    cropmetacast predict --species maize --genotype my.vcf.gz --expression leaf_TPM.csv --tissue leaf --out results/

Models trained on a user's own population with `cropmetacast train` are used in the same way: point the command at
the train output folder (`cropmetacast predict --models-dir OUT_OF_TRAIN --genotype new.vcf.gz --out results/`;
--species can then be left out); their datasets have kind "trained" in registry/datasets.json.

(`cropmetacast run` is the same command.) Inputs can be processed files (VCF, VCF.gz, BCF, PLINK, HapMap,
CSV/TSV/XLSX tables, NPZ; expression matrices with gene or transcript IDs in either orientation) or raw data
(FASTQ, FASTA, BAM, CRAM, or SRR/ERR/DRR run accessions), which are handed to cropmetacast.prepare; several files can
be given for each layer. Line names are read from the files (VCF header, PLINK .fam, HapMap header, table rows or
columns); nothing has to be ordered or numbered by hand. Each metabolite is predicted with its final model when the
supplied layers allow it, otherwise with its backup model (Rice210 genotype-only models when no usable transcriptome
is given; maize leaf transcriptome-only models when no genotype is given). Every value is the one that
`cropmetacast predict --model` gives for the same model and lines.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from . import multispecies as ms
from .config import MODELS_DIR, REGISTRY_DIR, resolve
from .inspector import InputError

SPECIES_DATASETS = {"maize": ("CUBIC_kernel", "CUBIC_leaf"), "rice": ("HZAU_leaf", "HZAU_grain", "Rice210"),
                    "canola": ("IPK", "RIPR_leaf")}
POPULATIONS = {"cubic": ("CUBIC_kernel", "CUBIC_leaf"), "hzau": ("HZAU_leaf", "HZAU_grain"), "rice210": ("Rice210",),
               "ipk": ("IPK",), "ripr": ("RIPR_leaf",)}
DATASET_TISSUE = {"CUBIC_kernel": "kernel", "CUBIC_leaf": "leaf", "HZAU_leaf": "leaf", "HZAU_grain": "grain",
                  "Rice210": "flag_leaf", "IPK": "seedling_shoot", "RIPR_leaf": "leaf"}
TISSUE_LABEL = {"kernel": "mature kernel", "leaf": "leaf", "grain": "mature grain", "flag_leaf": "flag leaf",
                "seedling_shoot": "shoot, 14 days after sowing"}
POPULATION_LABEL = {"CUBIC_kernel": "CUBIC (maize)", "CUBIC_leaf": "CUBIC (maize)", "HZAU_leaf": "HZAU diversity panel (rice)",
                    "HZAU_grain": "HZAU diversity panel (rice)", "Rice210": "Rice210, Zhenshan 97 x Minghui 63 RILs (rice)",
                    "IPK": "IPK B. napus lines (canola)", "RIPR_leaf": "RIPR B. napus diversity panel (canola)"}
# Transcriptome platforms that new users can reproduce: maize leaf (kallisto TPM on B73 RefGen_v5) and RIPR
# (log2(RPKM+1) on the listed gene models). Rice210 (Affymetrix array, 2008) and IPK (authors' own assembly)
# cannot be reproduced, so only their genotype-only models are used.
EXPRESSION_USABLE = ("CUBIC_leaf", "RIPR_leaf")
EXPRESSION_NOT_REPRODUCIBLE = {
    "Rice210": "the Rice210 transcriptome (Affymetrix Rice Genome Array, flag leaves, 2008) cannot be reproduced for new "
               "lines, so only genotype-only models are used",
    "IPK": "the IPK transcriptome (19,479 transcripts on the authors' own assembly gene models) cannot be reproduced for "
           "new lines, so only the genotype-only models are used"}
OUTPUT_FILES = ("cropmetacast_results.xlsx", "predictions.csv", "lower_90.csv", "upper_90.csv", "metabolites.csv",
                "lines.csv", "readme.csv", "run_provenance.json")
PREPARE_MISSING = ("{what} were given as raw data ({items}); these need the module cropmetacast.prepare (alignment, "
                   "variant calling or quantification), which is not installed in this copy of CropMetaCast ({reason}). "
                   "Install it with pip install \"cropmetacast[prepare]\" (the programs it runs are listed in its "
                   "documentation), or give processed files: genotypes as VCF/BCF/PLINK/HapMap or a table, expression "
                   "as a matrix with gene or transcript IDs.")
# Optional per-line reliability (cropmetacast.train): line_reliability(dataset=..., lines=[...], G=..., T=...,
# model_ids=[...]) -> {line: value} (a dict; when it has an attribute `note`, the note goes to the readme sheet).
# The lines sheet keeps an empty column when the function is not installed.
RELIABILITY_MODULES = ("cropmetacast.train", "cropmetacast.reliability")
RELIABILITY_FUNCTION = "line_reliability"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ datasets (released, and trained with cropmetacast train)
def _is_trained(dataset):
    return ms.datasets().get(dataset, {}).get("kind") == "trained"


def _dataset_tissue(dataset):
    return DATASET_TISSUE.get(dataset) or ms.tissue_key(ms.datasets().get(dataset, {}).get("tissue"))


def _population_label(dataset):
    if dataset in POPULATION_LABEL:
        return POPULATION_LABEL[dataset]
    d = ms.datasets().get(dataset, {})
    return f"{d.get('population') or dataset} (trained with cropmetacast train)"


def _tissue_label(dataset):
    t = _dataset_tissue(dataset)
    if t in TISSUE_LABEL:
        return TISSUE_LABEL[t]
    return ms.datasets().get(dataset, {}).get("tissue_label") or ("not recorded" if t == "unknown" else t)


def trained_datasets(species=None):
    """Datasets of the models folder written by cropmetacast train (all, or those of `species` or without a species)."""
    out = []
    for name, d in ms.datasets().items():
        if d.get("kind") != "trained":
            continue
        sp = ms.species_key(d.get("species"))
        if species is None or sp in (species, "unknown"):
            out.append(name)
    return out


def species_datasets(species):
    """Datasets that predict --species uses: the released datasets of the species present in the models folder,
    then datasets trained with cropmetacast train."""
    out = []
    registry = Path(REGISTRY_DIR)
    for ds in SPECIES_DATASETS.get(species, ()):
        if ds.startswith("CUBIC"):
            if (registry / "index_maize.json").exists():
                out.append(ds)
        elif ms.datasets().get(ds, {}).get("kind") not in (None, "trained"):
            out.append(ds)
    return out + [d for d in trained_datasets(species) if d not in out]


def _tissue_matches(user, dataset):
    if not user:
        return True
    u = str(user).strip().lower().replace("-", " ").replace("_", " ")
    t = _dataset_tissue(dataset)
    if t == "unknown":            # trained without a recorded tissue
        return True
    if "flag" in u or "旗叶" in u:
        return t == "flag_leaf"
    if u in ("leaf", "leaves", "叶", "叶片"):
        return t == "leaf"
    if u in ("kernel", "kernels", "grain", "grains", "seed", "seeds", "籽粒", "种子"):
        return t in ("kernel", "grain")
    if "shoot" in u or "seedling" in u or "幼苗" in u or "地上部" in u:
        return t == "seedling_shoot"
    raise InputError("Unknown tissue; use leaf, kernel (grain), flag_leaf or shoot.")


def _population_datasets(species, population):
    """Datasets selected by --population: auto (every population of the species), a population (CUBIC, HZAU, Rice210,
    IPK, RIPR) or a dataset name; several can be separated by commas."""
    available = species_datasets(species)
    if population is None or str(population).strip().lower() in ("", "auto", "all"):
        return available
    chosen = []
    trained = trained_datasets(species)
    for part in str(population).replace(";", ",").split(","):
        key = part.strip()
        if not key:
            continue
        found = (POPULATIONS.get(key.lower())
                 or next(((d,) for d in list(SPECIES_DATASETS.get(species, ())) + trained if d.lower() == key.lower()), None)
                 or next(((d,) for d in trained if str(ms.datasets()[d].get("population", "")).lower() == key.lower()), None))
        if not found:
            names = ", ".join(["auto", "CUBIC", "HZAU", "Rice210", "IPK", "RIPR"] + list(SPECIES_DATASETS.get(species, ()))
                              + trained)
            raise InputError(f"Unknown population {key!r}; use one of {names}.")
        bad = [d for d in found if d not in SPECIES_DATASETS.get(species, ()) and d not in trained]
        if bad:
            raise InputError(f"Population {key} is not a {species} population.")
        chosen += [d for d in found if d not in chosen]
    return chosen


def _metabolite_names():
    return _metabolite_names_at(str(Path(REGISTRY_DIR) / "model_index.csv"))


@lru_cache(maxsize=2)
def _metabolite_names_at(path):
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except OSError:
        return {}
    if "metabolite_name" not in frame.columns:
        return {}
    return dict(zip(frame["model_id"], frame["metabolite_name"]))


def _cards(dataset):
    from .tools import _dataset_cards
    return _dataset_cards(dataset, include_fallbacks=True)


def _layers_of(card):
    return tuple(card["input_layers"])


def _mode(card):
    layers = card["input_layers"]
    return "T" if layers == ["T"] else "G+T" if "T" in layers else "G"


# ------------------------------------------------------------------ raw data and file types
def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [str(value)]
    return [str(v) for v in value if v is not None and str(v).strip()]


def _prepare_module(what, items):
    try:
        return importlib.import_module("cropmetacast.prepare")
    except ImportError as exc:
        shown = ", ".join(Path(x).name for x in items[:4]) + (" ..." if len(items) > 4 else "")
        raise InputError(PREPARE_MISSING.format(what=what, items=shown, reason=f"{type(exc).__name__}: {exc}"[:200]))


def _prepared_path(value):
    """prepare returns a path, or (path, value_type), or a dict with 'path' (and 'value_type')."""
    if isinstance(value, dict):
        return str(value["path"]), value.get("value_type")
    if isinstance(value, (tuple, list)):
        return str(value[0]), (value[1] if len(value) > 1 else None)
    return str(value), None


def is_sample_sheet(path) -> bool:
    """True for a sample sheet of raw data (sample name, then FASTQ/BAM files or run accessions per row), which goes to
    cropmetacast.prepare, rather than a genotype or expression table."""
    import csv
    import re
    p = Path(path)
    if not p.is_file() or p.suffix.lower() not in (".tsv", ".txt", ".csv"):
        return False
    rows = []
    with open(p, encoding="utf-8-sig", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i > 60:
                break
            if line.strip() and not line.startswith("#"):
                rows.append(re.split(r"\t|,", line.rstrip("\r\n")))
    body = rows[1:] if rows and rows[0] and rows[0][0].strip().lower() in ("sample", "sample_id", "name", "id", "line") else rows
    if not body or min(len(r) for r in body) < 2:
        return False
    from .readers import ACCESSION

    def raw_value(v):
        v = v.strip()
        if not v:
            return False
        if ACCESSION.fullmatch(v):
            return True
        q = Path(v).expanduser()
        q = q if q.is_absolute() else p.parent / q
        return q.exists() and readers_kind(q.name) == "raw"
    return all(raw_value(r[1]) for r in body[:50])


def readers_kind(name):
    from .readers import classify_input
    return classify_input(name)


def _prepare_status(path):
    """The status that cropmetacast.prepare wrote with a file it made, when it is not a released route (the RIPR route
    from raw RNA-seq is experimental): read from the VCF header or from the JSON file next to a matrix."""
    import gzip
    path = Path(path)
    name = path.name.lower()
    try:
        if name.endswith((".vcf", ".vcf.gz", ".vcf.bgz")):
            opener = gzip.open if name.endswith((".gz", ".bgz")) else open
            with opener(path, "rt", errors="replace") as fh:
                for line in fh:
                    if not line.startswith("##"):
                        break
                    if line.startswith("##cropmetacast_status="):
                        return line.split("=", 1)[1].strip()
            return None
        side = path.with_suffix(".json")
        if side.is_file():
            status = json.loads(side.read_text(encoding="utf-8")).get("status")
            return status if status and status != "released" else None
    except (OSError, ValueError):
        return None
    return None


def sites_table(species, folder) -> Path:
    """The model SNPs of a species as a CSV (chrom, pos, id, ref, alt, assembly, population) for variant calling:
    rice, the 63,582 HZAU SNPs (IRGSP-1.0; dosage counts alt); maize, the 90,256 CUBIC grid markers (B73 AGPv3; dosage
    counts the second HapMap allele, written as alt); canola, the 353,955 RIPR SNPs (CHROM = gene model, POS = position
    in it, ref = the base in the identifier; dosage counts non-reference alleles; called from leaf mRNA-seq reads).
    IPK array SNPs and Rice210 bins have no positions that reads could be called at."""
    from . import readers
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"model_sites_{species}.csv"
    if species == "rice":
        s = readers.hzau_snps()
        frame = pd.DataFrame(dict(chrom=[f"chr{c:02d}" for c in s["chrom"]], pos=s["pos"], id=s["ids"], ref=s["ref"],
                                  alt=s["alt"], assembly="IRGSP-1.0", population="HZAU"))
    elif species == "maize":
        from .conversion import panel_alleles, reference_g_ids
        names = [str(x) for x in reference_g_ids()]
        alleles, _ = panel_alleles()
        chrom, pos = zip(*(n.split("_", 1) for n in names))
        frame = pd.DataFrame(dict(chrom=chrom, pos=[int(p) for p in pos], id=names,
                                  ref=[(alleles.get(n) or ("", ""))[0] for n in names],
                                  alt=[(alleles.get(n) or ("", ""))[1] for n in names], assembly="B73 AGPv3",
                                  population="CUBIC"))
    else:
        s = readers.ripr_snps()
        frame = pd.DataFrame(dict(chrom=s["gene"], pos=s["pos"], id=s["ids"], ref=s["ref"], alt="",
                                  assembly="RIPR gene models (Darmor-bzh Bna, B. oleracea TO1000 Bo, B. rapa Chiifu v2.0 Cab)",
                                  population="RIPR"))
    frame.to_csv(path, index=False)
    return path


def resolve_inputs(items, layer, species, tissue, work, threads, notes, prepare_options=None, trained=None):
    """Turn the user's genotype or expression inputs into processed files: raw data and run accessions go to
    cropmetacast.prepare (all of one layer together), BCF is converted to VCF.gz; returns [(path, value_type)].
    prepare_options: extra keyword arguments for prepare (e.g. max_reads); trained: name of a dataset trained with
    cropmetacast train whose markers raw genotypes are called at (instead of the model SNPs of the species)."""
    from . import readers
    files, raw = [], []
    for item in items:
        kind = readers.classify_input(item)
        if kind in ("raw", "accession") or Path(item).is_dir() or (kind == "table" and is_sample_sheet(item)):
            raw.append(item)
            continue
        path = Path(item)
        if kind == "plink" and not path.is_file():
            path = path.with_suffix(".bed")
        if not path.is_file():
            raise InputError(f"Input file not found: {item}")
        if kind == "bcf":
            path = readers.bcf_to_vcf(path, Path(work) / "bcf_as_vcf")
            notes.append(f"{Path(item).name} was converted from BCF to VCF.gz.")
        status = _prepare_status(path)
        if status:
            notes.append(f"{Path(item).name}: {status}")
        files.append((str(path), None))
    if raw:
        what = "Genotypes" if layer == "G" else "Expression data"
        module = _prepare_module(what, raw)
        out_dir = Path(work) / ("genotypes" if layer == "G" else "expression")
        out_dir.mkdir(parents=True, exist_ok=True)
        extra = dict(prepare_options or {})
        if layer == "G" and trained:
            from .train.bundle import sites_table as trained_sites
            d = ms.datasets()[trained]
            sp = ms.species_key(d.get("species"))
            if sp not in SPECIES_DATASETS:
                raise InputError(f"Raw genotype data for the trained dataset {trained} need its species (rice, maize or "
                                 "canola), which was not given at training; give a genotype file instead.")
            try:
                sites = trained_sites(trained, work)
            except ValueError as exc:
                raise InputError(str(exc)) from exc
            ref = (d.get("genotype_source") or {}).get("reference_fasta")
            if ref and Path(ref).is_file() and "reference_fasta" not in extra:
                extra["reference_fasta"] = ref
            result = module.genotypes(raw, sp, str(sites), str(out_dir), threads, **extra)
        elif layer == "G":
            result = module.genotypes(raw, species, str(sites_table(species, work)), str(out_dir), threads, **extra)
        else:
            result = module.expression(raw, species, tissue, str(out_dir), threads, **extra)
        path, value_type = _prepared_path(result)
        if not Path(path).is_file():
            raise InputError(f"cropmetacast.prepare did not write the {layer} file it returned ({path}).")
        status = _prepare_status(path)
        if status:
            notes.append(f"{Path(path).name}: {status}")
        notes.append(f"{len(raw)} raw {('genotype' if layer == 'G' else 'expression')} inputs were processed by "
                     f"cropmetacast.prepare into {Path(path).name}.")
        if species == "canola" and not trained and not status:
            notes.append("Experimental: RIPR genotypes and expression from raw RNA-seq reads are approximate (genotype "
                         "agreement with the RIPR training genotypes about 82% in the test of docs/raw_inputs.md).")
        files.append((path, value_type))
    return files


# ------------------------------------------------------------------ reading the input files
def _read_npz_layers(path, dataset):
    """An NPZ already in model order (the input of predict --model / predict-all)."""
    data = ms._read_npz(path)
    d = ms.datasets()[dataset]
    out = {}
    samples = data.get("samples")
    for layer in ("G", "T"):
        value = data.get(layer)
        if value is None or layer not in d["n_features"]:
            continue
        matrix = np.asarray(value, float)
        if matrix.ndim != 2 or matrix.shape[1] != int(d["n_features"][layer]):
            continue
        ids = data.get(f"{layer.lower()}_ids")
        if ids is not None:
            ms.check_feature_ids(dataset, {layer: ids})
        names = [str(x) for x in samples] if samples is not None else [f"sample_{i + 1}" for i in range(len(matrix))]
        out[layer] = (names, matrix, {"format": "NPZ in model order"}, [])
    if not out:
        raise InputError(f"The NPZ holds no matrix with the feature count of {dataset}.")
    return out


_SNP_FILE = (".vcf", ".vcf.gz", ".vcf.bgz", ".bed", ".bim", ".fam", ".hmp", ".hmp.txt", ".hmp.gz", ".hmp.txt.gz",
             ".hapmap", ".hapmap.gz")
_NOT_FROM_SNP_FILES = {
    "Rice210": "Rice210 models take genotypes as the 1,619 parental bins of the Zhenshan 97 x Minghui 63 cross (Bin1 ... "
               "Bin1619 in a table); these bins are specific to this cross and cannot be derived from SNP files of other "
               "varieties",
    "IPK": "IPK models take genotypes as a table of the 12,546 array SNPs by name (for example Bn-A01-p5512); the "
           "released data hold no genome positions for these SNPs, so they cannot be matched by position",
}


def _read_trained_genotypes(path, dataset):
    """Genotypes for a dataset trained with cropmetacast train: read as train reads them (VCF/PLINK/HapMap through
    the inspector, tables with the fast reader, NPZ) and aligned to the training markers by marker ID; when REF/ALT are
    known on both sides, swapped alleles flip the dosage and other alleles are set missing."""
    from .train.bundle import marker_table
    from .train.io import TrainInputError, read_genotypes
    try:
        samples, markers, G, meta = read_genotypes(path)
    except TrainInputError as exc:
        raise InputError(str(exc)) from exc
    ids, ref, alt = marker_table(dataset)
    position = {m: j for j, m in enumerate(markers)}
    model_cols = [k for k, m in enumerate(ids) if m in position]
    file_cols = [position[ids[k]] for k in model_cols]
    out = np.full((len(samples), len(ids)), np.nan)
    flipped = mismatch = 0
    values = np.asarray(G[:, file_cols], float)
    alleles = meta.get("alleles")
    if alleles is not None and ref is not None and model_cols:
        fr = np.asarray(alleles[0], object)[file_cols]
        fa = np.asarray(alleles[1], object)[file_cols]
        mr, ma = np.asarray(ref, object)[model_cols], np.asarray(alt, object)[model_cols]
        same = (fr == mr) & (fa == ma)
        swap = (fr == ma) & (fa == mr) & ~same
        bad = ~(same | swap)
        values[:, swap] = 2 - values[:, swap]
        values[:, bad] = np.nan
        flipped, mismatch = int(swap.sum()), int(bad.sum())
    out[:, model_cols] = values
    info = dict(format=meta.get("format"), features_in_file=len(markers), features_matched=len(model_cols),
                flipped=flipped, allele_mismatch=mismatch)
    warnings = []
    if mismatch:
        warnings.append(f"{mismatch} markers have alleles other than those of the training data and were set missing.")
    if alleles is None or ref is None:
        warnings.append("Markers were matched by ID only (the allele direction could not be checked).")
    return list(samples), out, info, warnings


def _read_trained_expression(path, dataset, declared, notes):
    """Expression for a dataset trained with cropmetacast train: matched to the training features by ID; the values are
    used as given (they must be on the scale used at training)."""
    from . import readers
    from .train.bundle import gene_ids
    ids = gene_ids(dataset)
    if not ids:
        raise InputError(f"The models of {dataset} were trained without expression data.")
    if str(path).lower().endswith(".npz"):
        from .train.io import TrainInputError, read_table
        try:
            samples, names, X, _ = read_table(path, "Expression", ("T", "values", "X"),
                                              ("gene_names", "transcript_ids", "T_ids", "feature_ids", "t_ids", "names"))
        except TrainInputError as exc:
            raise InputError(str(exc)) from exc
        position = {g: j for j, g in enumerate(names)}
        T = np.full((len(samples), len(ids)), np.nan)
        cols = [k for k, g in enumerate(ids) if g in position]
        T[:, cols] = X[:, [position[ids[k]] for k in cols]]
        info = dict(features_matched=len(cols))
    else:
        samples, T, info = readers.read_table_by_ids(path, ids, "expression")
    scale = ms.datasets()[dataset].get("expression_scale")
    note = "Expression values are used as given, on the scale of the training data"
    notes.append(note + (f" ({scale})." if scale else "."))
    if declared and scale and readers.normal_scale(declared) != readers.normal_scale(scale):
        raise InputError(f"The models of {dataset} were trained on {scale}; the expression was declared as {declared}.")
    info["value_type"] = declared or scale
    return list(samples), T, info, []


def _read_genotype_file(path, dataset, options):
    """(samples, n x features matrix, info, warnings) of one genotype file for one dataset, or InputError."""
    name = Path(path).name.lower()
    from . import readers
    if _is_trained(dataset):
        return _read_trained_genotypes(path, dataset)
    if dataset.startswith("CUBIC"):
        from .conversion import prepare_input
        card = next(c for c in _cards(dataset) if "G" in c["input_layers"])
        prepared = prepare_input(path, card, coordinate_reference=options.get("coordinate_reference"),
                                 genotype_coding=options.get("genotype_coding"), allow_panel_lookup=False,
                                 tissue=DATASET_TISSUE[dataset])
        if prepared.get("G") is None:
            raise InputError("The file holds no genotype matrix.")
        return (list(prepared["samples"]), np.asarray(prepared["G"], float),
                dict(format=prepared["conversion_metadata"].get("source_format"), coverage_g=prepared["coverage_g"],
                     conversion=prepared["conversion_metadata"]), list(prepared["warnings"]))
    if name.endswith(".npz"):
        layers = _read_npz_layers(path, dataset)
        if "G" not in layers:
            raise InputError(f"The NPZ has no genotype matrix of {dataset}.")
        return layers["G"]
    if dataset in ("HZAU_leaf", "HZAU_grain"):
        return readers.hzau_genotypes(path)
    if dataset == "RIPR_leaf":
        return readers.ripr_genotypes(path)
    if name.endswith(_SNP_FILE):
        raise InputError(_NOT_FROM_SNP_FILES[dataset])
    ids = ms.model_feature_ids(dataset)["G"]
    samples, G, info = readers.read_table_by_ids(path, ids, "genotype")
    warnings = []
    if dataset == "IPK":
        warnings.append("IPK genotype table: values are taken with the coding of Data S1 of Knoch et al. (2021) (0/1/2), "
                        "matched by array SNP name; the allele direction cannot be checked because the released SNP list "
                        "has no alleles.")
    if dataset == "Rice210":
        finite = G[np.isfinite(G)]
        if finite.size and not np.isin(finite, [0, 1, 2]).all():
            raise InputError("Rice210 bins must be coded 0, 1 or 2 as in the Rice210 training data (homozygous bins 0 and 2).")
        warnings.append("Rice210 bins are specific to the cross Zhenshan 97 x Minghui 63; the models apply to progeny of "
                        "this cross only.")
    finite = G[np.isfinite(G)]
    if finite.size and (finite.min() < 0 or finite.max() > 2):
        raise InputError("Genotype values must be 0, 1 or 2 (allele dosage).")
    return samples, G, info, warnings


def _read_genotypes(files, dataset, options, cache):
    """Every genotype file read for one dataset and joined by line; cached per population."""
    key = ("G", "HZAU" if dataset in ("HZAU_leaf", "HZAU_grain") else "CUBIC" if dataset.startswith("CUBIC") and
           not _is_trained(dataset) else dataset)
    if key in cache:
        if isinstance(cache[key], Exception):
            raise cache[key]
        return cache[key]
    from . import readers
    try:
        parts = [_read_genotype_file(path, dataset, options) for path, _ in files]
        result = readers.merge_lines(parts, "genotype")
        if len(parts) > 1 and dataset.startswith("CUBIC"):
            result[2]["coverage_g"] = ms._coverage(result[1], None)
    except Exception as exc:
        cache[key] = exc
        raise
    cache[key] = result
    return result


@lru_cache(maxsize=1)
def _maize_t_reference():
    card = next(c for c in _cards("CUBIC_leaf") if c["input_layers"] == ["G", "T"])
    with np.load(resolve(card["shared_T_path"]), allow_pickle=False) as z:
        names = [str(x) for x in z["gene_names"]]
        return names, z["keep"].astype(bool), z["mean"].astype(float), z["scale"].astype(float)


def _maize_in_model_order(data):
    """Values of an inspector table in the order of the 39,756 maize transcripts (exact transcript IDs, v5 gene IDs, or
    v4 gene IDs with a single v5 gene); used only to find the scale of the values."""
    import re
    from .conversion import v4_v5_map
    names, keep, mean, scale = _maize_t_reference()
    exact = {n: i for i, n in enumerate(names)}
    gene = {n.split("_T")[0]: i for i, n in enumerate(names)}
    out = np.full((len(data.samples), len(names)), np.nan)
    for j, feature in enumerate(data.features):
        k = exact.get(feature)
        if k is None and "_T" not in feature:
            g = re.split(r"_P\d+|\.t\d+|\.\d+$", feature)[0]
            k = gene.get(g)
            if k is None:
                choices = v4_v5_map().get(g, ())
                k = gene.get(choices[0]) if len(choices) == 1 else None
        if k is not None:
            out[:, k] = data.values[:, j]
    return out[:, keep], mean[keep], scale[keep]


def _scale_note(found):
    return f"Expression scale recognised as {found['scale']} ({found['evidence']})."


def _maize_expression(path, declared, options, notes):
    """Maize leaf expression: the scale is taken from --value-type or recognised from the values; FPKM/RPKM are turned
    into TPM over the supplied transcripts before the conversion of cropmetacast.conversion."""
    from . import readers
    from .conversion import prepare_input
    from .inspector import read_input
    card = next(c for c in _cards("CUBIC_leaf") if c["input_layers"] == ["G", "T"])
    scale = readers.normal_scale(declared)
    if scale is None or scale in ("FPKM", "RPKM"):
        data = read_input(path)
        if data.layer != "T":
            raise InputError("The expression file holds no maize B73 RefGen_v5 (or v4) transcript or gene IDs.")
        if scale is None:
            values, mean, sd = _maize_in_model_order(data)
            found = readers.detect_scale(values, "maize", mean, sd)
            if found["scale"] == "counts":
                scale = "counts"
                notes.append("Expression values are read counts; they are turned into TPM with the transcript lengths "
                             "(--lengths-path).")
            elif not found["certain"]:
                raise InputError("The scale of the expression values could not be recognised (" + found["evidence"]
                                 + "); give it with --value-type (TPM, FPKM, counts, 'log1p TPM', 'log2(TPM+1)').")
            else:
                scale = found["scale"]
                notes.append(_scale_note(found))
                if scale == "TPM":
                    sums = np.nansum(np.where(np.isfinite(data.values), data.values, 0), axis=1)
                    if not np.allclose(sums, 1e6, rtol=0.03):
                        notes.append("The values are on a linear scale but do not sum to 1,000,000 per line, so they "
                                     "were taken as TPM of a subset of transcripts; if they are FPKM or RPKM, give "
                                     "--value-type FPKM.")
        if scale in ("FPKM", "RPKM"):
            values = np.asarray(data.values, float)
            if np.nanmin(values) < 0:
                raise InputError("FPKM values cannot be negative.")
            tpm = values / np.nansum(values, axis=1, keepdims=True) * 1e6
            work = Path(options["work_dir"]) / "expression"
            work.mkdir(parents=True, exist_ok=True)
            path = work / (Path(path).name.split(".")[0] + "_TPM_from_FPKM.csv")
            pd.DataFrame(tpm, index=data.samples, columns=data.features).to_csv(path, index_label="line")
            notes.append("FPKM/RPKM were turned into TPM over the supplied transcripts (TPM = FPKM / sum of FPKM x 10^6); "
                         "this is exact only when every transcript was quantified.")
            scale = "TPM"
    prepared = prepare_input(str(path), card, value_type=scale, lengths_path=options.get("lengths_path"),
                             allow_panel_lookup=False, tissue="leaf")
    if prepared.get("T") is None:
        raise InputError("The expression file holds no maize B73 RefGen_v5 (or v4) transcript or gene IDs.")
    info = dict(coverage_t=prepared["coverage_t"], T_feature_mask=prepared["T_feature_mask"],
                coverage_t_full_universe=prepared["coverage_t_full_universe"], value_type=scale,
                conversion=prepared["conversion_metadata"])
    return list(prepared["samples"]), np.asarray(prepared["T"], float), info, list(prepared["warnings"])


def _ripr_t_reference():
    """Training mean and standard deviation of the RIPR genes, from the transcriptome state that the RIPR models use
    anyway (no second copy of the training matrix); genes constant in training get NaN."""
    st = ms.dataset_state("RIPR_leaf")["KT"]
    n = int(ms.datasets()["RIPR_leaf"]["n_features"]["T"])
    mean, sd = np.full(n, np.nan), np.full(n, np.nan)
    mean[st["cols"]], sd[st["cols"]] = st["mu"], st["sc"]
    return mean, sd


def _ripr_expression(path, declared, options, notes):
    from . import readers
    ids = ms.model_feature_ids("RIPR_leaf")["T"]
    samples, T, info = readers.read_table_by_ids(path, ids, "expression")
    scale = readers.normal_scale(declared)
    if scale == "FPKM":
        scale = "RPKM"
    if scale in ("TPM", "log1p TPM", "log2(TPM+1)", "log2TPM"):
        raise InputError("RIPR models use log2(RPKM + 1); TPM cannot be turned into RPKM. Give RPKM (or FPKM) or "
                         "log2(RPKM + 1) values.")
    if scale is None:
        mean, sd = _ripr_t_reference()
        found = readers.detect_scale(T, "canola", mean, sd)
        if found["scale"] != "counts" and not found["certain"]:
            raise InputError("The scale of the expression values could not be recognised (" + found["evidence"]
                             + "); give it with --value-type (RPKM, FPKM or 'log2(RPKM+1)').")
        scale = found["scale"]
        if scale != "counts":
            notes.append(_scale_note(found))
    if scale == "counts":
        raise InputError("RIPR expression must be RPKM/FPKM or log2(RPKM + 1); read counts need gene lengths and library "
                         "sizes (give raw reads to let cropmetacast.prepare quantify them).")
    candidates = readers.scale_candidates("canola")
    if scale not in candidates:
        raise InputError(f"Unknown expression scale {declared!r} for RIPR; use RPKM, FPKM or 'log2(RPKM+1)'.")
    finite = T[np.isfinite(T)]
    if scale != "log2RPKM" and finite.size and finite.min() < 0:
        raise InputError("Expression values must not be negative.")
    with np.errstate(all="ignore"):
        T = candidates[scale](T)
    if scale != "log2(RPKM+1)":
        notes.append(f"Expression converted from {scale} to log2(RPKM + 1).")
    info["value_type"] = scale
    return samples, T, info, []


def _read_expression_file(path, value_type, dataset, options, notes):
    name = Path(path).name.lower()
    if _is_trained(dataset):
        return _read_trained_expression(path, dataset, options.get("value_type") or value_type, notes)
    if name.endswith(".npz") and dataset != "CUBIC_leaf":
        layers = _read_npz_layers(path, dataset)
        if "T" not in layers:
            raise InputError(f"The NPZ has no expression matrix of {dataset}.")
        return layers["T"]
    declared = options.get("value_type") or value_type
    if dataset == "CUBIC_leaf":
        return _maize_expression(path, declared, options, notes)
    return _ripr_expression(path, declared, options, notes)


def _read_expression(files, dataset, options):
    from . import readers
    notes = []
    parts = [_read_expression_file(path, vt, dataset, options, notes) for path, vt in files]
    samples, T, info, warnings = readers.merge_lines(parts, "expression")
    if len(parts) > 1 and dataset == "CUBIC_leaf" and not _is_trained(dataset):
        mask = info["T_feature_mask"]
        info["coverage_t"] = float(np.isfinite(T[:, mask]).any(axis=0).mean())
        info["coverage_t_full_universe"] = float(np.isfinite(T).any(axis=0).mean())
    return samples, T, info, list(dict.fromkeys(notes + warnings))


def _reliability_function():
    for name in RELIABILITY_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        function = getattr(module, RELIABILITY_FUNCTION, None)
        if callable(function):
            return function, f"{name}.{RELIABILITY_FUNCTION}"
    return None, None


# ------------------------------------------------------------------ choosing models
def _choose_models(cards, have):
    """One model per metabolite: the final model when its layers are supplied, otherwise its backup model."""
    finals = [c for c in cards if not c.get("is_fallback")]
    backups = {}
    for c in cards:
        if c.get("is_fallback"):
            backups.setdefault(c.get("fallback_for"), []).append(c)
    chosen = []
    for final in finals:
        if set(final["input_layers"]) <= have:
            chosen.append((final, final, "final model"))
            continue
        usable = [b for b in backups.get(final["id"], []) if set(b["input_layers"]) <= have]
        if usable:
            chosen.append((final, usable[0], "backup model"))
        else:
            chosen.append((final, None, None))
    return chosen


def _metrics(card):
    cv = card.get("cv_metrics", {})
    rnd, gen = cv.get("random") or {}, cv.get("genetic") or {}
    conf = card.get("conformal") or {}
    return dict(r_cv_random=rnd.get("r"), R2_cv_random=rnd.get("R2"), r_cv_relatedness=gen.get("r"),
                R2_cv_relatedness=gen.get("R2"), interval_halfwidth_90=conf.get("q90"),
                interval_coverage_cv=conf.get("coverage"))


def _model_type(card):
    from .tools import _model_family
    return card.get("model_label") or _model_family(card)


def _unique_labels(rows):
    """Column labels: the metabolite name when the metabolite is named, otherwise its feature code; a dataset tag
    is added where the same label occurs in more than one dataset."""
    base = [r["metabolite_name"] or r["target"] for r in rows]
    counts = pd.Series(base).value_counts()
    labels = [b if counts[b] == 1 else f"{b} [{r['dataset']}]" for b, r in zip(base, rows)]
    counts = pd.Series(labels).value_counts()
    return [l if counts[l] == 1 else f"{l} [{r['model_id']}]" for l, r in zip(labels, rows)]


# ------------------------------------------------------------------ main
def run(species: str | None, out: str, genotype=None, expression=None, tissue: str | None = None,
        datasets: list | None = None, population: str | None = "auto", value_type: str | None = None,
        lengths_path: str | None = None, coordinate_reference: str | None = None, genotype_coding: str | None = None,
        threads: int | None = None, max_reads: int | None = None, chunk_reads: int | None = None) -> dict:
    """Predict every usable metabolite model of one species; see the module docstring. `genotype` and `expression`
    are a path, a run accession or a list of them. species can be None when the models folder holds models trained
    with cropmetacast train (all its trained datasets are then used). max_reads, chunk_reads: raw data only, use the
    first N reads (pairs) of each sample; align in chunks of N read pairs (an interrupted run keeps finished chunks)."""
    from .applicability import check_prepared, line_checks
    from . import predictor
    from .tools import _calibration, _models_release
    species = ms.species_key(species) if species else None
    if species is None and not trained_datasets():
        raise InputError("--species must be maize, rice or canola.")
    if species is not None and species not in SPECIES_DATASETS and not trained_datasets(species):
        raise InputError("--species must be maize, rice or canola.")
    g_items, t_items = _as_list(genotype), _as_list(expression)
    if not g_items and not t_items:
        raise InputError("Give genotype data (--genotype) and, optionally, expression data (--expression).")
    if t_items and not tissue:
        raise InputError("Give --tissue with --expression: the tissue in which the expression was measured.")
    if lengths_path and not Path(lengths_path).is_file():
        raise InputError(f"Input file not found: {lengths_path}")
    out_dir = Path(out)
    existing = [n for n in OUTPUT_FILES if (out_dir / n).exists()]
    if existing:
        raise InputError("The output folder already holds " + ", ".join(existing) + "; use a new folder.")
    chosen_ds = [d for d in _population_datasets(species, population) if _tissue_matches(tissue, d)]
    if datasets:
        unknown = [d for d in datasets if d not in SPECIES_DATASETS.get(species, ()) and d not in trained_datasets(species)]
        if unknown:
            raise InputError(f"Unknown dataset for {species}: {', '.join(unknown)}.")
        chosen_ds = [d for d in chosen_ds if d in datasets]
    if not chosen_ds:
        raise InputError(f"No {species} models for tissue {tissue!r} and population {population!r}.")
    threads = max(1, int(threads or min(8, os.cpu_count() or 1)))
    work = out_dir / "prepared"
    general_notes = []
    prepare_options = {k: int(v) for k, v in (("max_reads", max_reads), ("chunk_reads", chunk_reads)) if v}
    only_trained = all(_is_trained(d) for d in chosen_ds)
    if only_trained and len({tuple(ms.datasets()[d]["n_features"].items()) for d in chosen_ds}) > 1:
        trained_for_raw = None
    else:
        trained_for_raw = chosen_ds[0] if only_trained else None
    raw_species = species or (ms.species_key(ms.datasets()[chosen_ds[0]].get("species")) if only_trained else None)
    g_files = resolve_inputs(g_items, "G", raw_species, tissue, work, threads, general_notes, prepare_options,
                             trained=trained_for_raw)
    t_files = resolve_inputs(t_items, "T", raw_species, tissue, work, threads, general_notes, prepare_options)
    options = dict(value_type=value_type, lengths_path=lengths_path, coordinate_reference=coordinate_reference,
                   genotype_coding=genotype_coding, work_dir=str(work))
    names = _metabolite_names()
    reliability, reliability_name = _reliability_function()
    cache, skipped, used = {}, {}, []
    reliability_notes = {}
    all_lines, seen_lines = [], set()
    pred_cols, low_cols, high_cols, met_rows, line_rows = {}, {}, {}, [], []
    input_notes = {}

    def add_lines(names_):
        for x in names_:
            if x not in seen_lines:
                seen_lines.add(x)
                all_lines.append(x)

    for ds in chosen_ds:
        cards = _cards(ds)
        notes = []
        g = t = None
        if g_files:
            try:
                g = _read_genotypes(g_files, ds, options, cache)
            except (InputError, ValueError, KeyError, OSError) as exc:
                notes.append(f"genotype data not used: {exc}")
        if t_files:
            if ds in EXPRESSION_NOT_REPRODUCIBLE:
                notes.append(f"expression data not used: {EXPRESSION_NOT_REPRODUCIBLE[ds]}")
            elif ds in EXPRESSION_USABLE or (_is_trained(ds) and "T" in ms.datasets()[ds].get("layers", [])):
                try:
                    t = _read_expression(t_files, ds, options)
                except (InputError, ValueError, KeyError, OSError) as exc:
                    notes.append(f"expression data not used: {exc}")
            else:
                notes.append("expression data not used: the models of this dataset use genotypes only")
        have = set()
        if g is not None:
            have.add("G")
        if t is not None:
            have.add("T")
        choice = _choose_models(cards, have)
        if not any(model is not None for _, model, _ in choice):
            needs = sorted({"+".join(c["input_layers"]) for c in cards if not c.get("is_fallback")})
            skipped[ds] = "; ".join(notes + [f"no model can use the supplied layers (models need {' or '.join(needs)})"])
            continue
        used.append(ds)
        input_notes[ds] = list(dict.fromkeys(notes + (g[3] if g else []) + (t[3] if t else [])))
        thresholds = next(c for c in cards if not c.get("is_fallback"))["applicability_thresholds"]
        # ---- per-line coverage; lines below the refusal threshold are not predicted
        line_info = {}
        g_index = t_index = None
        if g is not None:
            gs, G, ginfo, _ = g
            add_lines(gs)
            cov = np.isfinite(G).mean(axis=1)
            for name_, c in zip(gs, cov):
                line_info.setdefault(name_, {})["genotype_coverage"] = float(c)
            g_index = {x: i for i, x in enumerate(gs)}
        if t is not None:
            ts, T, tinfo, _ = t
            add_lines(ts)
            mask = tinfo.get("T_feature_mask")
            sub = T[:, mask] if mask is not None else T
            cov = np.isfinite(sub).mean(axis=1)
            for name_, c in zip(ts, cov):
                line_info.setdefault(name_, {})["expression_coverage"] = float(c)
            t_index = {x: i for i, x in enumerate(ts)}
        g_low = float(thresholds.get("G_coverage_refuse_below", 0.9))
        g_warn = float(thresholds.get("G_coverage_warn_below", 0.98))
        t_low = float(thresholds.get("T_coverage_refuse_below", 0.9))
        t_warn = float(thresholds.get("T_coverage_warn_below", 0.95))

        def ok_line(name_, layers):
            info = line_info.get(name_, {})
            if "G" in layers and info.get("genotype_coverage", -1) < g_low:
                return False
            if "T" in layers and info.get("expression_coverage", -1) < t_low:
                return False
            return True

        # ---- one prepared input per layer combination
        groups = {}
        for final, model, role in choice:
            if model is not None:
                groups.setdefault(_layers_of(model), []).append((final, model, role))
        prepared_by_layers = {}
        for layers in groups:
            if layers == ("G",):
                lines = [x for x in g[0] if ok_line(x, "G")]
            elif layers == ("T",):
                lines = [x for x in t[0] if ok_line(x, "T")]
            else:
                lines = [x for x in g[0] if x in t_index and ok_line(x, "GT")]
            if not lines:
                prepared_by_layers[layers] = None
                continue
            arrays = {}
            if "G" in layers:
                arrays["G"] = np.ascontiguousarray(g[1][[g_index[x] for x in lines]], dtype=float)
            if "T" in layers:
                arrays["T"] = np.ascontiguousarray(t[1][[t_index[x] for x in lines]], dtype=float)
            for a in arrays.values():
                a.setflags(write=False)
            trained = _is_trained(ds)
            d = ms.datasets().get(ds)
            prepared = dict(samples=lines, sample_ids=lines, G=arrays.get("G"), T=arrays.get("T"),
                            species=(d.get("species") if trained else species) if not ds.startswith("CUBIC") or trained
                            else "Zea mays",
                            tissue=_dataset_tissue(ds), tissue_explicit=True, warnings=[])
            cubic = ds.startswith("CUBIC") and not trained
            if "G" in arrays:
                prepared["coverage_g"] = (g[2].get("coverage_g") if cubic else ms._coverage(arrays["G"], None))
                if d is not None:
                    prepared["g_platform"] = (d.get("platform") or {}).get("G")
                    if d.get("g_source_required"):
                        prepared["g_source"] = d["g_source_required"]
            if "T" in arrays:
                if cubic:
                    prepared.update(coverage_t=t[2]["coverage_t"], T_feature_mask=t[2]["T_feature_mask"],
                                    coverage_t_full_universe=t[2]["coverage_t_full_universe"])
                else:
                    prepared["coverage_t"] = ms._coverage(arrays["T"], None)
                    prepared["t_platform"] = (d.get("platform") or {}).get("T")
            prepared_by_layers[layers] = prepared
        # ---- per-line training-population checks
        stats = {}
        with ms.run_cache():
            for layers, prepared in prepared_by_layers.items():
                if prepared is None:
                    continue
                card = groups[layers][0][1]
                if "G" in layers:
                    if ds.startswith("CUBIC") and not _is_trained(ds):
                        lc = line_checks(prepared["G"], "G", card)
                        rel, q05 = lc["relatedness"], lc["relatedness_q05"]
                        maha, q99 = lc["mahalanobis"], lc["mahalanobis_q99"]
                    else:
                        rel, q05 = ms.line_relatedness(ds, prepared["G"]), float(ms.datasets()[ds]["relatedness_loo_q05"])
                        maha = q99 = None
                    for i, x in enumerate(prepared["samples"]):
                        s = stats.setdefault(x, {})
                        s["max_relatedness"] = float(rel[i])
                        s["relatedness_5th_percentile"] = q05
                        if maha is not None:
                            s["genotype_pc_distance"] = float(maha[i])
                            s["genotype_pc_distance_99th_percentile"] = q99
                if "T" in layers and ds.startswith("CUBIC") and not _is_trained(ds):
                    lc = line_checks(prepared["T"], "T", card)
                    for i, x in enumerate(prepared["samples"]):
                        s = stats.setdefault(x, {})
                        s["expression_pc_distance"] = float(lc["mahalanobis"][i])
                        s["expression_pc_distance_99th_percentile"] = lc["mahalanobis_q99"]
            # ---- predictions
            for final, model, role in choice:
                label_name = names.get(final["id"], "") or ""
                row = dict(model_id=None, metabolite_name=label_name, target=final.get("target"), dataset=ds,
                           population=_population_label(ds), tissue=_tissue_label(ds))
                if model is None:
                    row.update(model_id=final["id"], predicted="no", model_role="final model",
                               data_layers="+".join(final["input_layers"]), model_type=_model_type(final),
                               predictable="not predictable" if final.get("no_predictive_signal") else "yes",
                               note="needs " + "+".join(final["input_layers"]) + " ("
                                    + (EXPRESSION_NOT_REPRODUCIBLE.get(ds) or "the layer was not supplied") + ")",
                               unit=final.get("output_unit"), **_metrics(final))
                    met_rows.append(row)
                    continue
                prepared = prepared_by_layers.get(_layers_of(model))
                row.update(model_id=model["id"], model_role=role, data_layers="+".join(model["input_layers"]),
                           model_type=_model_type(model), unit=model.get("output_unit"),
                           predictable="not predictable" if model.get("no_predictive_signal") else "yes", **_metrics(model))
                if prepared is None:
                    row.update(predicted="no", note="no line passed the per-line coverage check")
                    met_rows.append(row)
                    continue
                checked = check_prepared(prepared, model)
                if checked["status"] == "REFUSE":
                    reasons = [d_["reason"] for d_ in checked["decisions"] if d_["status"] == "REFUSE"]
                    row.update(predicted="no", input_check="REFUSE", note="; ".join(reasons)[:500])
                    met_rows.append(row)
                    continue
                result = predictor.predict_arrays(model, T=prepared.get("T") if "T" in model["input_layers"] else None,
                                                  G=prepared.get("G") if "G" in model["input_layers"] else None,
                                                  mode=_mode(model))
                pred = np.asarray(result["prediction"], float).reshape(-1)
                if len(pred) != len(prepared["samples"]) or not np.isfinite(pred).all():
                    raise ValueError(f"Model {model['id']}: output length mismatch or non-finite values.")
                calibration = _calibration(model)
                q = float(calibration["q90"]) if calibration and calibration.get("q90") is not None else np.nan
                if calibration is not None and calibration.get("q90") is None:
                    calibration = None
                notes_ = []
                if role == "backup model":
                    notes_.append(f"backup model of {final['id']} (" + "+".join(model["input_layers"]) + " only)")
                if model.get("no_predictive_signal"):
                    notes_.append("not predictable: the value is the training-population mean")
                if calibration is None:
                    notes_.append("no prediction interval")
                for w in result.get("warnings", []) if isinstance(result, dict) else []:
                    notes_.append(w)
                row.update(predicted="yes", input_check=checked["status"], note="; ".join(notes_))
                for w in checked.get("warnings", []):
                    if w not in input_notes[ds] and not w.startswith("Not predictable") and "backup model" not in w \
                            and "Transcriptome-only backup" not in w:
                        input_notes[ds].append(w)
                key = len(met_rows)
                pred_cols[key] = pd.Series(pred, index=prepared["samples"])
                low_cols[key] = pd.Series(pred - q, index=prepared["samples"])
                high_cols[key] = pd.Series(pred + q, index=prepared["samples"])
                met_rows.append(row)
        # ---- lines sheet rows for this dataset
        predicted_lines = set()
        for layers, prepared in prepared_by_layers.items():
            if prepared is not None:
                predicted_lines |= set(prepared["samples"])
        ds_lines = (g[0] if g is not None else []) + [y for y in (t[0] if t is not None else []) if g is None or y not in g_index]
        line_reliability = {}
        if reliability is not None and ds_lines:
            try:
                def aligned(layer_data, index):
                    if layer_data is None:
                        return None
                    out_ = np.full((len(ds_lines), layer_data[1].shape[1]), np.nan)
                    for i, x in enumerate(ds_lines):
                        if x in index:
                            out_[i] = layer_data[1][index[x]]
                    return out_
                value = reliability(dataset=ds, lines=list(ds_lines), G=aligned(g, g_index or {}),
                                    T=aligned(t, t_index or {}),
                                    model_ids=[r["model_id"] for r in met_rows if r["dataset"] == ds and r.get("predicted") == "yes"])
                line_reliability = dict(value.items()) if hasattr(value, "items") else dict(zip(ds_lines, value))
                if getattr(value, "note", None):
                    reliability_notes[ds] = str(value.note)
            except Exception as exc:          # the column stays empty; the reason goes to the readme
                reliability_notes[ds] = f"not computed ({type(exc).__name__}: {str(exc)[:200]})"
        for x in ds_lines:
            info, s = line_info.get(x, {}), stats.get(x, {})
            warn = []
            gc, tc = info.get("genotype_coverage"), info.get("expression_coverage")
            if gc is not None and gc < g_low:
                warn.append(f"genotype coverage {100 * gc:.1f}% below {100 * g_low:.0f}%: not predicted")
            elif gc is not None and gc < g_warn:
                warn.append(f"genotype coverage {100 * gc:.1f}% below {100 * g_warn:.0f}%: missing markers set to the training mean")
            if tc is not None and tc < t_low:
                warn.append(f"expression coverage {100 * tc:.1f}% below {100 * t_low:.0f}%: not predicted with models that use expression")
            elif tc is not None and tc < t_warn:
                warn.append(f"expression coverage {100 * tc:.1f}% below {100 * t_warn:.0f}%")
            if g is not None and t is not None and (x not in g_index or x not in t_index):
                warn.append("only in the " + ("genotype" if x in g_index else "expression") + " data: models that need "
                            "both layers were not applied to this line")
            within = True
            if "max_relatedness" in s and s["max_relatedness"] < s["relatedness_5th_percentile"]:
                within = False
                warn.append("largest genomic relationship to the training lines below the 5th percentile of the training "
                            "lines' own values: outside the training population, predictions are less reliable")
            if "genotype_pc_distance" in s and s["genotype_pc_distance"] > s["genotype_pc_distance_99th_percentile"]:
                within = False
                warn.append("genotype far from the training lines (principal-component distance above the 99th percentile)")
            if "expression_pc_distance" in s and s["expression_pc_distance"] > s["expression_pc_distance_99th_percentile"]:
                within = False
                warn.append("expression profile far from the training lines (principal-component distance above the 99th percentile)")
            checked_any = "max_relatedness" in s or "expression_pc_distance" in s
            line_rows.append(dict(line=x, dataset=ds, population=_population_label(ds),
                                  genotype_coverage=gc, expression_coverage=tc,
                                  max_relatedness_to_training=s.get("max_relatedness"),
                                  relatedness_5th_percentile_of_training=s.get("relatedness_5th_percentile"),
                                  within_training_population=("yes" if within else "no") if checked_any else "not checked",
                                  reliability=line_reliability.get(x),
                                  predicted="yes" if x in predicted_lines else "no",
                                  status="not predicted" if x not in predicted_lines else ("WARN" if warn else "OK"),
                                  warnings="; ".join(warn)))
    if not met_rows or not line_rows:
        detail = "; ".join(f"{k}: {v}" for k, v in skipped.items())
        raise InputError("No model could be applied to these data" + (f" ({detail})" if detail else "") + ".")
    # models could be applied but no line passed the per-line input check (for example too few markers called from a
    # small number of reads): the workbook is still written, so that the lines sheet shows why
    # ---- assemble the tables
    labels = _unique_labels(met_rows)
    for r, l in zip(met_rows, labels):
        r["column"] = l
    order = [k for k in range(len(met_rows)) if k in pred_cols]

    def table(cols):
        frame = pd.DataFrame({labels[k]: cols[k] for k in order})
        return frame.reindex(all_lines).rename_axis("line")
    predictions, lower, upper = table(pred_cols), table(low_cols), table(high_cols)
    met_columns = ["column", "metabolite_name", "target", "dataset", "population", "tissue", "predicted", "model_id",
                   "model_role", "model_type", "data_layers", "r_cv_random", "R2_cv_random", "r_cv_relatedness",
                   "R2_cv_relatedness", "interval_halfwidth_90", "interval_coverage_cv", "predictable", "input_check",
                   "unit", "note"]
    metabolites = pd.DataFrame(met_rows).reindex(columns=met_columns)
    line_columns = ["line", "dataset", "population", "genotype_coverage", "expression_coverage",
                    "max_relatedness_to_training", "relatedness_5th_percentile_of_training",
                    "within_training_population", "reliability", "predicted", "status", "warnings"]
    lines = pd.DataFrame(line_rows).reindex(columns=line_columns)
    n_np = int(((metabolites.predicted == "yes") & (metabolites.predictable == "not predictable")).sum())
    n_backup = int(((metabolites.predicted == "yes") & (metabolites.model_role == "backup model")).sum())
    n_out = int((lines.within_training_population == "no").sum()) if len(lines) else 0
    for ds in used:
        input_notes[ds] = general_notes + input_notes[ds]
    readme = _readme(species, used, skipped, input_notes, predictions, metabolites, lines, n_np, n_backup, n_out,
                     reliability is not None, reliability_notes)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = _write(out_dir, predictions, lower, upper, metabolites, lines, readme)
    provenance = dict(tool_version=__version__, models_release=_models_release(), species=species, tissue=tissue,
                      population=population or "auto", datasets_used=used, datasets_not_used=skipped,
                      inputs=dict(genotype=g_items, expression=t_items),
                      input_files=[dict(layer=layer, path=str(Path(p).resolve()), sha256=_sha256(p))
                                   for layer, files in (("G", g_files), ("T", t_files)) for p, _ in files]
                                  + ([dict(layer="lengths", path=str(Path(lengths_path).resolve()),
                                           sha256=_sha256(lengths_path))] if lengths_path else []),
                      options={k: v for k, v in options.items() if k != "work_dir"}, threads=threads,
                      prepare_options=prepare_options or None,
                      models_dir=str(Path(MODELS_DIR)),
                      reliability_function=reliability_name,
                      n_lines=len(all_lines), n_metabolites_predicted=len(order),
                      n_not_predictable=n_np, n_backup_models=n_backup, outputs={k: Path(v).name for k, v in paths.items()})
    (out_dir / "run_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    paths["provenance"] = str(out_dir / "run_provenance.json")
    summary = []
    if not order:
        summary.append("No line passed the per-line input check, so nothing was predicted; the lines sheet gives the "
                       "coverage of each line and the reason.")
    for k, v in skipped.items():
        summary.append(f"{k} not used: {v}")
    if n_np:
        summary.append(f"{n_np} metabolites are not predictable from the supplied layers; their value is the training mean.")
    if n_backup:
        summary.append(f"{n_backup} metabolites were predicted with backup models.")
    if n_out:
        summary.append(f"{n_out} line x population checks found lines outside the training population (sheet lines).")
    n_not = int((metabolites.predicted == "no").sum())
    if n_not:
        summary.append(f"{n_not} metabolites of the used datasets could not be predicted with the supplied layers (sheet metabolites).")
    return dict(status="WARN" if summary else "OK",
                message=f"{len(order)} metabolites predicted for {len(all_lines)} lines ({', '.join(used)}).",
                warnings=summary, n_lines=len(all_lines), n_metabolites_predicted=len(order), datasets_used=used,
                datasets_not_used=skipped, paths=paths)


def _readme(species, used, skipped, input_notes, predictions, metabolites, lines, n_np, n_backup, n_out,
            has_reliability=False, reliability_notes=None):
    reliability_notes = reliability_notes or {}
    rows = [
        ("CropMetaCast", f"version {__version__}; models: {Path(MODELS_DIR).name}; species: {species or 'as trained'}"),
        ("predictions", "One row per line, one column per metabolite: predicted level. Columns are named by the metabolite "
                        "name where the metabolite is named, otherwise by its feature code; a dataset tag is added where "
                        "the same name occurs in two datasets (for example leaf and grain)."),
        ("scale", "Values are on the scale of the training data of each model (see the unit column of sheet metabolites; "
                  "for most models log2 relative signal or relative peak area). They are relative levels, not absolute "
                  "concentrations, and are comparable between lines for the same metabolite, not between metabolites."),
        ("lower_90, upper_90", "Lower and upper bounds of the 90% prediction interval (prediction -/+ the interval "
                               "half-width of the model card). Empty where the model has no interval. Coverage was "
                               "estimated by cross-validation on the training lines and can be lower for lines outside "
                               "the training population."),
        ("metabolites", "One row per metabolite: model used (final model, or backup model when the final model needs a "
                        "layer that was not supplied), model type, data layers used, cross-validated r and R2 "
                        "(random split and relatedness-based split), interval half-width and coverage, whether the "
                        "metabolite is predictable, and the result of the input check."),
        ("not predictable", "Metabolites whose cross-validated R2 (random split) was 0 or below: the value is the mean of "
                            "the training population and carries no information on differences between lines."),
        ("lines", "One row per line and training population: share of the model markers (and expression features) "
                  "present, largest genomic relationship to the training lines and the 5th percentile of the "
                  "training lines' own values, whether the line lies within the training population, and warnings. "
                  "Lines with less than 90% of the markers are not predicted. Lines outside the training population "
                  "are predicted, but less reliably: accuracy falls for lines unrelated to the training population."),
        ("reliability", "Column of sheet lines: the mean, over the predictable models used for the line in that "
                        "population, of the per-line reliability of the genomic prediction, 1 - PEV/(sigma_g2 K_ii) "
                        "(0 to 1; exact for GBLUP-type models, the reliability of the GBLUP model of the same "
                        "metabolite, 'GBLUP proxy', for other model types; see the rows 'reliability <population>'). "
                        "Use it to rank lines within a population: in held-out tests lines in the top third by "
                        "reliability were predicted more accurately than lines in the bottom third in 7 of 9 tests, "
                        "but it is not an estimate of the accuracy and it understates the loss for lines from another "
                        "population (docs/reliability.md). Empty where no model has a reliability (maize models; canola "
                        "WK, ENET and KRR models)." if has_reliability else
                        "Column of sheet lines: empty, because the per-line reliability function (cropmetacast.train) could not be "
                        "imported (it needs scikit-learn, a required dependency); the relatedness columns show how close each "
                        "line is to the training lines."),
        ("counts", f"{predictions.shape[0]} lines; {predictions.shape[1]} metabolites predicted; {n_np} not predictable; "
                   f"{n_backup} with backup models; {n_out} line x population checks outside the training population."),
    ]
    for ds in used:
        rows.append((f"population {ds}", _population_label(ds)))
        if has_reliability and ds in reliability_notes:
            rows.append((f"reliability {ds}", reliability_notes[ds]))
        for note in input_notes.get(ds, []):
            rows.append((f"input note {ds}", note))
    for ds, why in skipped.items():
        rows.append((f"not used {ds}", why))
    return pd.DataFrame(rows, columns=["item", "explanation"])


def _safe_cells(ws):
    for row in ws.iter_rows():
        for cell in row:
            if isinstance(cell.value, str) and cell.value[:1] in ("=", "+", "-", "@"):
                cell.data_type = "s"


def _write(out_dir, predictions, lower, upper, metabolites, lines, readme):
    paths = {}
    xlsx = out_dir / "cropmetacast_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        predictions.to_excel(writer, sheet_name="predictions")
        lower.to_excel(writer, sheet_name="lower_90")
        upper.to_excel(writer, sheet_name="upper_90")
        metabolites.to_excel(writer, sheet_name="metabolites", index=False)
        lines.to_excel(writer, sheet_name="lines", index=False)
        readme.to_excel(writer, sheet_name="readme", index=False)
        for name in ("predictions", "lower_90", "upper_90"):
            ws = writer.book[name]
            ws.freeze_panes = "B2"
            for cell in ws[1]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
        for name in ("metabolites", "lines", "readme"):
            ws = writer.book[name]
            ws.freeze_panes = "A2"
            _safe_cells(ws)
        ws = writer.book["readme"]
        ws.column_dimensions["A"].width = 24
        ws.column_dimensions["B"].width = 120
    paths["xlsx"] = str(xlsx)
    for name, frame, index in (("predictions", predictions, True), ("lower_90", lower, True), ("upper_90", upper, True),
                               ("metabolites", metabolites, False), ("lines", lines, False), ("readme", readme, False)):
        path = out_dir / f"{name}.csv"
        frame.to_csv(path, index=index, encoding="utf-8-sig", float_format="%.6f")
        paths[name] = str(path)
    return paths
