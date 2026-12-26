"""Traceable feature alignment and value conversion against the maize training references."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_ROOT, MODELS_DIR, REGISTRY_DIR, RESOURCES_DIR, resolve
from .inspector import InputData, InputError, read_input, namespace, value_type

SHARED_T = MODELS_DIR / "models/maize/leaf_shared/shared_T_training.npz"
MARKERS = MODELS_DIR / "models/maize/kernel/shared_G.npz"
GRID = DATA_ROOT / "geno/cubic_grid20kb.npz"
RAW_T = DATA_ROOT / "results/cubic_T_log1pTPM_390lines.npz"
ANNOTATION = RESOURCES_DIR
ALLELE_CACHE = REGISTRY_DIR / "references/grid_alleles.npz"
ALLELE_MANIFEST = ALLELE_CACHE.with_suffix(".json")


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(4*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _write_allele_manifest():
    sources=[]
    for path in [GRID]+[DATA_ROOT/f"geno/chr{c}_female.hmp.gz" for c in range(1,11)]:
        if path.exists():
            stat=path.stat()
            sources.append({"path":str(path),"sha256":_sha256(path),"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns})
    document={"cache_path":str(ALLELE_CACHE),"cache_sha256":_sha256(ALLELE_CACHE),"sources":sources,
              "rule":"Exact AGPv3 grid positions; dosage counts the second listed source HapMap allele."}
    ALLELE_MANIFEST.write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding="utf-8")


def _verify_allele_manifest():
    if not ALLELE_MANIFEST.exists():
        raise InputError("Allele cache is missing the source hash manifest; please have an administrator run build_allele_reference.")
    manifest=json.loads(ALLELE_MANIFEST.read_text(encoding="utf-8"))
    if _sha256(ALLELE_CACHE)!=manifest["cache_sha256"]:
        raise InputError("Allele cache hash mismatch; refusing to use a changed reference.")
    for source in manifest["sources"]:
        if "path" not in source:
            continue
        path=Path(source["path"])
        if not path.exists():
            raise InputError("Allele reference source file is missing; cannot verify local source.")
        stat=path.stat()
        if stat.st_size!=source["bytes"] or stat.st_mtime_ns!=source["mtime_ns"]:
            if _sha256(path)!=source["sha256"]:
                raise InputError("Allele reference source hash mismatch; refusing to use a changed reference.")
    return manifest["cache_sha256"]


@lru_cache(maxsize=1)
def reference_t_ids():
    with np.load(SHARED_T, allow_pickle=False) as z:
        return tuple(z["gene_names"].astype(str))


@lru_cache(maxsize=4)
def model_t_reference(path):
    """The frozen keep mask defines coverage; alignment retains the full axis."""
    with np.load(path, allow_pickle=False) as z:
        names, keep = tuple(z["gene_names"].astype(str)), z["keep"].astype(bool)
    if keep.shape != (len(names),) or not keep.any():
        raise InputError("Fixed T feature filter mask is invalid.")
    keep.setflags(write=False)
    return names, keep


@lru_cache(maxsize=1)
def reference_g_ids():
    with np.load(MARKERS, allow_pickle=False) as z:
        return tuple(z["marker_names"].astype(str))


@lru_cache(maxsize=1)
def v4_v5_map():
    mapping = {}
    with (ANNOTATION / "B73v4_to_B73v5.tsv").open(encoding="utf-8-sig") as fh:
        for line in fh:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 2:
                continue
            source, dest = fields[:2]
            mapping[source] = tuple(x for x in dest.split(",") if x)
    return mapping


def build_allele_reference():
    """Recover dosage orientation from the exact source HapMaps, without changing them."""
    if ALLELE_CACHE.exists():
        if not ALLELE_MANIFEST.exists():
            _write_allele_manifest()
        _verify_allele_manifest()
        return ALLELE_CACHE
    names = reference_g_ids()
    lookup = {marker: i for i, marker in enumerate(names)}
    a0, a1 = np.full(len(names), "", dtype="U1"), np.full(len(names), "", dtype="U1")
    source_files = []
    for chrom in range(1, 11):
        path = DATA_ROOT / f"geno/chr{chrom}_female.hmp.gz"
        if not path.exists():
            continue
        source_files.append(str(path))
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            next(fh)
            for line in fh:
                head = line.split("\t", 4)
                marker = f"{chrom}_{head[3]}"
                idx = lookup.get(marker)
                if idx is None:
                    continue
                alleles = head[1].split("/")
                if len(alleles) == 2 and all(len(a) == 1 for a in alleles):
                    a0[idx], a1[idx] = alleles
    ALLELE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ALLELE_CACHE, marker_names=np.array(names), ref=a0, alt=a1,
                        sources=np.array(source_files), dosage_rule="second listed HapMap allele")
    _write_allele_manifest()
    return ALLELE_CACHE


def panel_alleles():
    if not ALLELE_CACHE.exists():
        return {}, "Panel NPZ does not store alleles; the source HapMap allele cache has not been built yet."
    return _read_alleles(_verify_allele_manifest()), ""


@lru_cache(maxsize=1)
def _read_alleles(cache_sha):
    with np.load(ALLELE_CACHE, allow_pickle=False) as z:
        found = {str(m): (str(a), str(b)) for m, a, b in zip(z["marker_names"], z["ref"], z["alt"]) if a and b}
    return found


@lru_cache(maxsize=2)
def _inverse_chain(path):
    """Index query coordinates to source coordinates; one-to-many hits stay ambiguous."""
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "chain":
                _, _, tc, _, strand, ts, _, qc, qsz, qs, qstart, _, _ = fields
                if strand != "+":
                    raise InputError("Chain file contains an unsupported source chain orientation.")
                tc, qc = tc.removeprefix("chr"), qc.removeprefix("chr")
                t, q, qsz = int(ts), int(qstart), int(qsz)
                sign = 1 if qs == "+" else -1
                continue
            size = int(fields[0])
            start = q if sign == 1 else qsz - q - size
            source_at_start = t if sign == 1 else t + size - 1
            rows.setdefault(qc, []).append((start, start + size, tc, source_at_start, sign))
            if len(fields) == 3:
                t += size + int(fields[1]); q += size + int(fields[2])
    index = {}
    for chrom, blocks in rows.items():
        a = np.array(blocks, dtype=[("start", "i8"), ("end", "i8"), ("tc", "U32"), ("base", "i8"), ("sign", "i1")])
        a.sort(order="start")
        index[chrom] = a, np.maximum.accumulate(a["end"])
    return index


def _lift_inverse(chrom, pos, path):
    index = _inverse_chain(str(path))
    chrom = str(chrom).removeprefix("chr")
    if chrom not in index:
        return None
    p = int(pos) - 1
    a, ends = index[chrom]
    lo, hi = np.searchsorted(ends, p, side="right"), np.searchsorted(a["start"], p, side="right")
    hits = {(str(r["tc"]), int(r["base"] + r["sign"] * (p - r["start"]) + 1), int(r["sign"]))
            for r in a[lo:hi] if r["start"] <= p < r["end"]}
    return next(iter(hits)) if len(hits) == 1 else None


def marker_to_v3(marker, assembly):
    match = re.fullmatch(r"(?:chr)?(\d+)[_:](\d+)(?:[_:].*)?", marker, re.I)
    if not match:
        return None
    c, p = match.group(1), int(match.group(2))
    sign = 1
    key = str(assembly).lower()
    chain_dir = RESOURCES_DIR
    if any(x in key for x in ("v5", "nam-5", "nam5")):
        result = _lift_inverse(c, p, chain_dir / "B73_RefGen_v4_to_Zm-B73-REFERENCE-NAM-5.0.chain.gz")
        if result is None:
            return None
        c, p, s = result; sign *= s
        key = "v4"
    if any(x in key for x in ("v4", "refgen_v4", "agpv4")):
        result = _lift_inverse(c, p, chain_dir / "AGPv3_to_B73_RefGen_v4.chain.gz")
        if result is None:
            return None
        c, p, s = result; sign *= s
    elif key and not any(x in key for x in ("v3", "agpv3", "未声明", "unknown")):
        raise InputError("Unrecognized genome coordinate reference; please specify AGPv3, B73 v4, or B73 v5.")
    return f"{c}_{p}", sign


def _lengths(options, data):
    lengths = options.get("lengths")
    if lengths is None and options.get("lengths_path"):
        frame = pd.read_csv(options["lengths_path"], sep=None, engine="python")
        if frame.shape[1] < 2:
            raise InputError("Length file must have two columns: feature ID and length (bp).")
        lengths = dict(zip(frame.iloc[:, 0].astype(str), pd.to_numeric(frame.iloc[:, 1], errors="coerce")))
    if lengths is None:
        lengths = data.metadata.get("lengths")
    if lengths is None:
        raise InputError("Refusing counts-to-TPM conversion: per-feature transcript length (bp) must be provided.")
    if isinstance(lengths, dict):
        lengths = [lengths.get(x, np.nan) for x in data.features]
    lengths = np.asarray(lengths, float)
    if lengths.shape != (len(data.features),) or not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise InputError("Lengths must correspond one-to-one with all input features and be finite positive numbers (bp).")
    return lengths


def _convert_t(data, options, warnings, model_card=None):
    ns, species, _ = namespace(data.features)
    if species not in ("Zea mays", "unknown"):
        raise InputError("Expression features belong to a different species and cannot be mapped to the maize model.")
    if ns not in ("B73_v4", "B73_v5"):
        raise InputError("Expression input only supports verifiable B73 v4/v5; v3 gene IDs lack reliable gene-by-gene mapping.")
    if ns=="B73_v4":
        warnings.append("v4→v5 only verifies gene correspondence; isoform equivalence or quantification reference consistency is not verified. Source expression values must correspond to the representative transcript of the fixed model.")
    vals = np.array(data.values, dtype=float, copy=True)
    kind = str(options.get("value_type") or value_type(data)[0]).lower().replace(" ", "").replace("_", "")
    data.metadata["effective_value_type"]=str(options.get("value_type") or value_type(data)[0])
    if kind in ("rawcounts", "counts", "count"):
        if np.any(vals[np.isfinite(vals)] < 0):
            raise InputError("Raw counts cannot be negative.")
        rate = vals / _lengths(options, data)
        totals = np.nansum(rate, axis=1)
        if (totals <= 0).any():
            raise InputError("The length-corrected sum for the counts sample must be greater than zero.")
        vals = rate / totals[:, None] * 1e6
        warnings.append("TPM has been computed from counts using the input lengths; missing transcripts will change the denominator, so please verify the input is a complete quantification result.")
        kind = "tpm"
    if kind in ("tpm",):
        if np.any(vals[np.isfinite(vals)] < 0):
            raise InputError("TPM cannot be negative.")
        vals = np.log1p(vals)
    elif kind in ("log1ptpm", "log(tpm+1)", "ln(tpm+1)"):
        if np.any(vals[np.isfinite(vals)] < 0):
            raise InputError("log1p(TPM) cannot be negative.")
    elif kind in ("log2(tpm+1)", "log2p1tpm", "log2tpm+1"):
        if np.any(vals[np.isfinite(vals)] < 0):
            raise InputError("log2(TPM+1) cannot be negative.")
        vals *= np.log(2.)
    elif kind in ("log2tpm", "log2(tpm)"):
        vals = np.logaddexp(0., vals * np.log(2.))
    else:
        raise InputError("Value units cannot be safely converted: please specify TPM, log1p TPM, log2(TPM+1), or counts; FPKM is not automatically treated as TPM.")
    ref, keep = model_t_reference(str(resolve((model_card or {}).get("shared_T_path", SHARED_T))))
    ref_gene = {name.split("_T")[0]: i for i, name in enumerate(ref)}
    exact = {name: i for i, name in enumerate(ref)}
    out = np.full((len(data.samples), len(ref)), np.nan)
    used = set()
    ambiguous = 0
    for j, name in enumerate(data.features):
        gene = re.split(r"_T\d+|_P\d+|\.t\d+", name)[0]
        if ns == "B73_v4":
            choices = v4_v5_map().get(gene, ())
            if len(choices) != 1:
                ambiguous += 1
                continue
            gene = choices[0]
        if ns == "B73_v5" and "_T" in name and name not in exact:
            # The project uses one selected representative transcript, not a sum over isoforms.
            continue
        idx = exact.get(name, ref_gene.get(gene))
        if idx is None:
            continue
        if idx in used:
            raise InputError("Multiple input features map to the same model gene; silent summation or duplication of expression values is prohibited.")
        out[:, idx] = vals[:, j]; used.add(idx)
    if ambiguous:
        warnings.append(f"In the v4→v5 mapping, {ambiguous} features are missing or one-to-many; kept as missing rather than duplicating expression values.")
    if not any("_T" in name for name in data.features):
        warnings.append("Input is gene-level IDs; mapped per the model's unique representative transcript per gene. Must confirm values come from the same representative transcript; summing arbitrary transcripts is not guaranteed to match the training input.")
    data.metadata["coverage_t_full_universe"] = len(used) / len(ref)
    coverage = sum(bool(keep[i]) for i in used) / int(keep.sum())
    return out, coverage


def _convert_g(data, options, warnings):
    vals = np.array(data.values, dtype=np.float32, copy=True)
    coding = str(options.get("genotype_coding") or value_type(data)[0])
    data.metadata["effective_genotype_coding"]=coding
    if coding == "-1/0/1":
        vals += 1
        warnings.append("Shifted -1/0/1 dosage to 0/1/2.")
    if coding != "nucleotides" and not np.isin(vals[np.isfinite(vals)], [0, 1, 2]).all():
        raise InputError("Genotype dosage must be 0/1/2; for -1/0/1 please explicitly declare the encoding.")
    assembly = options.get("coordinate_reference") or data.metadata.get("coordinate_reference", data.metadata.get("assembly", ""))
    data.metadata["effective_coordinate_reference"]=str(assembly or "AGPv3 assumed; exact grid matches only")
    ref_names = reference_g_ids()
    grid_index = {name: i for i, name in enumerate(ref_names)}
    alleles, unavailable = panel_alleles()
    refs, alts = data.metadata.get("ref"), data.metadata.get("alt")
    if refs is None and data.metadata.get("alleles"):
        pairs = [str(x).split("/") for x in data.metadata["alleles"]]
        refs, alts = [x[0] for x in pairs], [x[1] for x in pairs]
    out = np.full((len(data.samples), len(ref_names)), np.nan, np.float32)
    complement = str.maketrans("ACGT", "TGCA")
    selection = replicate_grid_selection(data, vals, assembly)
    selected = selection.pop("selected_indices")
    data.metadata["grid_selection"] = selection
    if selection["replicated"]:
        warnings.append("Reproduced, on the full 1379-line reference panel, the selection rule of first biallelic site per 20 kb window with call rate≥0.9 and MAF≥0.05; only exact sites on the fixed grid are retained.")
    else:
        warnings.append("Original full reference line set not available; cannot reproduce the reference-set filtering of dense SNPs; only exact sites on the fixed grid are matched.")
    matched, flipped, mismatch, unchecked = set(), 0, 0, 0
    for j, marker in enumerate(data.features):
        if selected is not None and j not in selected:
            continue
        mapped = marker_to_v3(marker, assembly)
        if mapped is None or mapped[0] not in grid_index:
            continue
        marker, strand = mapped
        k = grid_index[marker]
        if k in matched:
            raise InputError("Multiple input sites map to the same AGPv3 grid site; cannot be safely merged.")
        column = vals[:, j]
        pair = alleles.get(marker)
        a0, a1 = (str(refs[j]).upper() if refs else ""), (str(alts[j]).upper() if alts else "")
        if strand == -1:
            a0, a1 = a0.translate(complement), a1.translate(complement)
        if "nucleotide_calls" in data.metadata:
            if pair is None:
                raise InputError("Nucleotide matrix lacks panel allele reference; cannot be converted to consistent dosage.")
            calls = np.array(data.metadata["nucleotide_calls"])[:, j]
            column = np.full(len(calls), np.nan, np.float32)
            for row, call in enumerate(calls):
                call = re.sub(r"[/|]", "", str(call)).upper()
                if strand == -1:
                    call = call.translate(complement)
                if len(call) == 1:
                    call *= 2
                if len(call) == 2 and all(x in pair for x in call):
                    column[row] = call.count(pair[1])
        elif pair and a1:
            if (not a0 or a0 == pair[0]) and a1 == pair[1]:
                pass
            elif (not a0 or a0 == pair[1]) and a1 == pair[0]:
                column = 2. - column; flipped += 1
            else:
                mismatch += 1
                continue
        else:
            unchecked += 1
        out[:, k] = column; matched.add(k)
    if not assembly:
        warnings.append("Coordinate version not declared; only attempting exact match against AGPv3 grid, reference version must be verified.")
    if unchecked:
        warnings.append(f"{unchecked} matched sites lack verifiable alleles; dosage direction unverified." + unavailable)
    if mismatch:
        warnings.append(f"{mismatch} coordinate-matched sites have incompatible alleles; treated as missing.")
    if flipped:
        warnings.append(f"Flipped dosage for {flipped} sites according to panel HapMap second-allele direction.")
    # Exact positions include the identical first qualifying SNPs on dense source data.
    # Substituting a different SNP from the same bin would change the trained features.
    warnings.append("Using exact sites from the fixed grid; other SNPs in dense input do not replace the training site for the same 20 kb window.")
    return out, len(matched) / len(ref_names)


def replicate_grid_selection(data, vals=None, assembly=None):
    """Frozen cubic_geno.py rule; only eligible with every original reference line."""
    reference_ids = set((RESOURCES_DIR / "CUBIC_GCMS_1379_line_ids.txt").read_text(encoding="utf-8-sig").split())
    info = {"replicated": False, "reference_n": len(reference_ids), "selected_indices": None}
    if not reference_ids.issubset(data.samples):
        return info
    # Reference coordinates must be AGPv3 for the original 20 kb bin rule.
    assembly = str(assembly or data.metadata.get("coordinate_reference", data.metadata.get("assembly", ""))).lower()
    if assembly and "v3" not in assembly:
        return info
    vals = data.values if vals is None else vals
    mask = np.array([sample in reference_ids for sample in data.samples])
    selected, done = set(), set()
    positions = []
    for j, marker in enumerate(data.features):
        match = re.fullmatch(r"(?:chr)?(\d+)[_:](\d+)", marker, re.I)
        if match:
            positions.append((int(match.group(1)), int(match.group(2)), j))
    for chrom, pos, j in sorted(positions):
        key = (chrom, pos // 20000)
        if key in done:
            continue
        col = vals[mask, j]
        good = np.isfinite(col)
        if good.mean() < .9:
            continue
        freq = float(np.mean(col[good])) / 2.
        if min(freq, 1 - freq) < .05:
            continue
        selected.add(j); done.add(key)
    info.update(replicated=True, selected_indices=selected, selected_n=len(selected))
    return info


def _panel_lookup(samples, include_t):
    try:
        GRID.exists()
    except FileNotFoundError:
        raise InputError("Line-ID lookup needs the public CUBIC panel matrices; set CROPMETACAST_DATA (see README).")
    with np.load(GRID, allow_pickle=False) as z:
        ids = z["ids"].astype(str)
        lookup = {x: i for i, x in enumerate(ids)}
        if any(s not in lookup for s in samples):
            raise InputError("There are line IDs not present in the CUBIC genotype panel.")
        all_g = z["G"]
        g = all_g[[lookup[s] for s in samples]].copy()
    t = None
    if include_t:
        # Trusted frozen local file contains object-string gene names.
        with np.load(RAW_T, allow_pickle=True) as z:
            lookup = {str(x): i for i, x in enumerate(z["ids"])}
            if all(s in lookup for s in samples):
                t = z["T"][[lookup[s] for s in samples]].astype(float)
    return t, g


def prepare_input(path, model_card=None, **options):
    """Return internal matrices only; public tools strip arrays before serialization."""
    data = read_input(path)
    warnings = []
    samples = list(data.samples)
    inferred = namespace(data.features)[1]
    declared = data.metadata.get("species", "unknown")
    if any(str(s) not in ("Zea mays", "unknown", "maize", "玉米", "") for s in (inferred, declared)):
        raise InputError("The species evidence in the input file is inconsistent with the maize model; this cannot be overridden by parameters.")
    species = str(options.get("species") or data.metadata.get("species") or namespace(data.features)[1])
    if species in ("maize", "玉米"):
        species = "Zea mays"
    if species not in ("Zea mays", "unknown"):
        raise InputError("Current model is not applicable to the input species.")
    tissue_explicit = bool(options.get("tissue") or data.metadata.get("tissue"))
    tissue = str(options.get("tissue") or data.metadata.get("tissue") or (model_card or {}).get("tissue") or "leaf")
    layers = {data.layer: data, **data.extra_layers}
    if options.get("genotype_path"):
        supplied = read_input(options["genotype_path"])
        if supplied.layer != "G":
            raise InputError("The accompanying genotype file must contain a G matrix.")
        lookup = {name: i for i, name in enumerate(supplied.samples)}
        if any(name not in lookup for name in samples):
            raise InputError("Genotype file is missing some expression samples; sample IDs must correspond exactly.")
        supplied.values = supplied.values[[lookup[name] for name in samples]]
        if "nucleotide_calls" in supplied.metadata:
            supplied.metadata["nucleotide_calls"] = [supplied.metadata["nucleotide_calls"][lookup[name]] for name in samples]
        supplied.samples = samples
        layers["G"] = supplied
    t = g = None
    ct = cg = None
    panel_lookup_used=False
    if data.layer == "panel_ids":
        if not options.get("allow_panel_lookup", True):
            raise InputError("Input contains only line IDs, but panel lookup is disabled.")
        t, g = _panel_lookup(samples, include_t=True)
        panel_lookup_used=True
        ct, cg = (1. if t is not None else None), 1.
        species = "Zea mays"
        warnings.append("Using measured data from the fixed CUBIC panel for lookup; outputs for lines within the training set do not represent external validation.")
    else:
        if "T" in layers:
            t, ct = _convert_t(layers["T"], options, warnings, model_card)
            species = "Zea mays"
        if "G" in layers:
            g, cg = _convert_g(layers["G"], options, warnings)
            if species == "unknown":
                warnings.append("Locus ID alone cannot confirm species; matching against the maize AGPv3 grid, please verify the species.")
        elif "G" in (model_card or {}).get("input_layers", ["G", "T"]) and options.get("allow_panel_lookup", True):
            try:
                _, g = _panel_lookup(samples, include_t=False)
                panel_lookup_used=True
                cg = 1.
                warnings.append("No genotype uploaded; used the same CUBIC line ID to look up genotype from the fixed panel.")
            except InputError:
                pass
    conversion_metadata={"source_format":data.metadata.get("format"),"input_namespace":namespace(data.features)[0],
                         "input_value_type":data.metadata.get("effective_value_type",data.metadata.get("value_type")),
                         "output_T_value_type":"log1p TPM" if t is not None else None,
                         "genotype_coding":layers.get("G",data).metadata.get("effective_genotype_coding"),
                         "coordinate_reference":layers.get("G",data).metadata.get("effective_coordinate_reference"),
                         "panel_lookup_used":panel_lookup_used,"grid_selection":layers.get("G",data).metadata.get("grid_selection"),
                         "allele_reference_manifest":str(ALLELE_MANIFEST) if g is not None and ALLELE_MANIFEST.exists() else None}
    if data.layer=="panel_ids":
        conversion_metadata.update(input_value_type="frozen panel lookup",genotype_coding="0/1/2; second source HapMap allele",coordinate_reference="B73 AGPv3.25")
    return {"samples": samples, "sample_ids": samples, "T": t, "G": g,
            "T_feature_mask": model_t_reference(str(resolve((model_card or {}).get("shared_T_path", SHARED_T))))[1] if t is not None else None,
            "coverage_t_full_universe": (1. if data.layer == "panel_ids" else layers.get("T", data).metadata.get("coverage_t_full_universe")) if t is not None else None,
            "T_ids": list(reference_t_ids()) if t is not None else [], "G_ids": list(reference_g_ids()) if g is not None else [],
            "T_value_type": "log1p TPM", "coverage_t": ct, "coverage_g": cg, "species": species,
            "tissue": tissue, "tissue_explicit": tissue_explicit, "warnings": warnings, "reasons": warnings,
            "status": "WARN" if warnings else "OK", "source_path": str(Path(path).resolve()),"conversion_metadata":conversion_metadata}
