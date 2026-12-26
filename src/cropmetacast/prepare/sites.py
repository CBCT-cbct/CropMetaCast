"""Marker sites to genotype: the model marker sets, user site lists, and liftover of sites between assemblies."""
from __future__ import annotations

import bisect
import gzip
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import catalog
from ._util import PrepareError, log, run, tool_path
from .references import chrom_map, fasta_names

COMPLEMENT = str.maketrans("ACGTacgtN", "TGCAtgcaN")
COLUMNS = ["id", "chrom", "pos", "ref", "alt"]


def _models_dir(models_dir=None) -> Path:
    if models_dir:
        return Path(models_dir)
    from ..config import models_dir as md
    return md()


def load_marker_set(name: str, models_dir=None) -> pd.DataFrame:
    """Model markers as a table: id, chrom, pos (1-based), ref, alt (alt may be empty), model_index.

    ref/alt of genome marker sets are the panel alleles; ref is checked against the genome later.
    """
    spec = catalog.MARKER_SETS[name]
    base = _models_dir(models_dir)
    path = base / spec["file"]
    if not path.exists():
        raise PrepareError(f"{spec['file']} not found in the models record ({base}); set --models-dir or CROPMETACAST_MODELS.")
    if name == "HZAU":
        df = pd.read_csv(path, dtype={"chrom": str})
        out = pd.DataFrame({"id": df["id"].astype(str), "chrom": df["chrom"].astype(str), "pos": df["pos"].astype(int),
                            "ref": df["ref"].astype(str).str.upper(), "alt": df["alt"].astype(str).str.upper()})
    elif name == "CUBIC":
        df = pd.read_csv(path)
        chrom_pos = df["marker"].astype(str).str.split("_", expand=True)
        out = pd.DataFrame({"id": df["marker"].astype(str), "chrom": chrom_pos[0], "pos": chrom_pos[1].astype(int)})
        alleles = base / spec["alleles"]
        if alleles.exists():
            with np.load(alleles, allow_pickle=False) as z:
                amap = dict(zip(z["marker_names"].astype(str), zip(z["ref"].astype(str), z["alt"].astype(str))))
            pairs = [amap.get(m, ("", "")) for m in out["id"]]
            # dosage of the CUBIC models counts the second listed HapMap allele (alt below)
            out["ref"] = [a for a, _ in pairs]
            out["alt"] = [b for _, b in pairs]
        else:
            log.warning("grid_alleles.npz is missing: CUBIC alleles will be taken from the genome and the reads")
            out["ref"], out["alt"] = "", ""
    elif name == "RIPR":
        ids = [l.strip() for l in open(path) if l.strip()]
        parts = [i.rsplit(":", 2) for i in ids]
        out = pd.DataFrame({"id": ids, "chrom": [p[0] for p in parts], "pos": [int(p[1]) for p in parts],
                            "ref": "", "alt": "", "named_allele": [p[2].upper() for p in parts]})
    else:
        raise PrepareError(f"The {name} markers ({spec['coordinates']}) cannot be genotyped from sequence data: {spec.get('needs', '')}.")
    out["model_index"] = np.arange(len(out))
    return out


def load_site_file(path: str) -> pd.DataFrame:
    """User sites: VCF(.gz) or a table with chrom, pos[, ref, alt, id] (header optional)."""
    path = Path(path)
    if not path.exists():
        raise PrepareError(f"Site file not found: {path}")
    name = path.name.lower()
    if name.endswith((".vcf", ".vcf.gz", ".bcf")):
        rows = []
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.split("\t", 6)
                for alt in f[4].split(",")[:1]:
                    rows.append((f[2] if f[2] != "." else f"{f[0]}_{f[1]}", f[0], int(f[1]), f[3].upper(), alt.upper() if alt != "." else ""))
        df = pd.DataFrame(rows, columns=COLUMNS)
    else:
        sep = "," if name.endswith(".csv") else None
        df = pd.read_csv(path, sep=sep, engine="python", header=None, dtype=str, comment="#")
        first = [str(x).lower() for x in df.iloc[0]]
        if "chrom" in first or "pos" in first or "chr" in first:
            df.columns = first
            df = df.iloc[1:]
        else:
            df.columns = ["chrom", "pos", "ref", "alt", "id"][: df.shape[1]] + [f"x{i}" for i in range(max(0, df.shape[1] - 5))]
        df = df.rename(columns={"chr": "chrom", "position": "pos", "marker": "id", "name": "id"})
        if "chrom" not in df or "pos" not in df:
            raise PrepareError("Site table needs columns chrom and pos (optionally ref, alt, id).")
        for col in ("ref", "alt"):
            df[col] = df[col].fillna("").astype(str).str.upper() if col in df else ""
        if "id" not in df:
            df["id"] = df["chrom"].astype(str) + "_" + df["pos"].astype(str)
        df = df[COLUMNS].copy()
        df["pos"] = df["pos"].astype(int)
    df = df[(df["ref"].str.len() <= 1) & (df["alt"].str.len() <= 1)].reset_index(drop=True)
    df["model_index"] = np.arange(len(df))
    return df


def fetch_bases(fasta: Path, chroms, positions, chunk: int = 20000) -> list[str]:
    """Reference bases at 1-based positions (samtools faidx; FASTA must be indexed)."""
    samtools = tool_path("samtools")
    out = []
    chroms, positions = list(chroms), list(positions)
    import subprocess, tempfile
    for start in range(0, len(chroms), chunk):
        regions = [f"{c}:{p}-{p}" for c, p in zip(chroms[start:start + chunk], positions[start:start + chunk])]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            fh.write("\n".join(regions) + "\n")
            reg = fh.name
        res = subprocess.run([samtools, "faidx", str(fasta), "-r", reg], capture_output=True, text=True)
        Path(reg).unlink(missing_ok=True)
        if res.returncode != 0:
            raise PrepareError("samtools faidx failed: " + res.stderr[-500:])
        seqs, cur = [], None
        for line in res.stdout.splitlines():
            if line.startswith(">"):
                if cur is not None:
                    seqs.append(cur)
                cur = ""
            else:
                cur += line.strip()
        if cur is not None:
            seqs.append(cur)
        if len(seqs) != len(regions):
            raise PrepareError("samtools faidx returned an unexpected number of sequences.")
        out.extend(s.upper()[:1] or "N" for s in seqs)
    return out


def attach_reference(sites: pd.DataFrame, fasta: Path, aliases: dict, kind: str = "genome") -> tuple[pd.DataFrame, dict]:
    """Map site chromosomes to the reference, read the reference base and orient ref/alt to it.

    Returns the sites that can be genotyped (with ref_chrom, ref, alt, flipped) and a summary.
    """
    names = fasta_names(Path(str(fasta) + ".fai"))
    cmap = chrom_map(sites["chrom"].unique(), names, aliases)
    df = sites.copy()
    df["ref_chrom"] = df["chrom"].map(cmap)
    summary = {"n_sites": int(len(df)), "chrom_unmapped": int(df["ref_chrom"].isna().sum())}
    df = df[df["ref_chrom"].notna()].copy()
    lengths = df["ref_chrom"].map(names)
    beyond = df["pos"] > lengths
    summary["beyond_sequence_end"] = int(beyond.sum())
    df = df[~beyond].copy()
    df["genome_base"] = fetch_bases(fasta, df["ref_chrom"], df["pos"])
    panel_ref, panel_alt = df["ref"].astype(str), df["alt"].astype(str)
    if "named_allele" in df:  # RIPR ids carry one allele
        named = df["named_allele"]
        df["ref"] = df["genome_base"]
        df["alt"] = np.where(named != df["genome_base"], named, "")
        summary["named_allele_equals_reference"] = int((named == df["genome_base"]).sum())
        df["flipped"] = False
        keep = df["genome_base"].isin(list("ACGT"))
    else:
        g = df["genome_base"]
        same = panel_ref == g
        swapped = (panel_alt == g) & ~same
        comp_ref = panel_ref.str.translate(COMPLEMENT)
        comp_alt = panel_alt.str.translate(COMPLEMENT)
        comp_same = (comp_ref == g) & ~same & ~swapped
        comp_swapped = (comp_alt == g) & ~same & ~swapped & ~comp_same
        unknown = (panel_ref == "") | (panel_alt == "")
        df["ref"] = g
        df["alt"] = np.select([same, swapped, comp_same, comp_swapped], [panel_alt, panel_ref, comp_alt, comp_ref], "")
        # flipped: the reference base is the panel's second allele (dosage must count REF instead of ALT)
        df["flipped"] = swapped | comp_swapped
        summary.update(ref_matches_panel_first=int(same.sum()), ref_matches_panel_second=int(swapped.sum()),
                       complement=int((comp_same | comp_swapped).sum()),
                       panel_alleles_not_in_reference=int((~(same | swapped | comp_same | comp_swapped) & ~unknown).sum()),
                       panel_alleles_unknown=int(unknown.sum()))
        keep = (df["alt"] != "") | unknown
        keep &= g.isin(list("ACGT"))
    summary["genotypable"] = int(keep.sum())
    df = df[keep].copy()
    order = {n: i for i, n in enumerate(names)}
    df["_o"] = df["ref_chrom"].map(order)
    df = df.sort_values(["_o", "pos"]).drop(columns="_o").reset_index(drop=True)
    return df, summary


def write_bcftools_sites(df: pd.DataFrame, path: Path) -> tuple[Path, bool]:
    """Site file for bcftools -T: CHROM POS REF,ALT when all alleles are known, else CHROM POS. bgzip + tabix."""
    path = Path(path)
    with_alleles = bool((df["alt"].astype(str) != "").all())
    tmp = path.with_suffix("")
    with open(tmp, "w") as fh:
        for c, p, r, a in zip(df["ref_chrom"], df["pos"], df["ref"], df["alt"]):
            fh.write(f"{c}\t{p}\t{r},{a}\n" if with_alleles else f"{c}\t{p}\n")
    run([tool_path("bgzip"), "-f", str(tmp)])
    run([tool_path("tabix"), "-f", "-s1", "-b2", "-e2", str(path)])
    return path, with_alleles


class Chain:
    """Forward liftover with a UCSC chain file (t = source assembly, q = target assembly)."""

    def __init__(self, path):
        self.blocks = defaultdict(list)  # tName -> [(tStart, tEnd, qName, qStart, qStrand, qSize)]
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            header = None
            for line in fh:
                f = line.split()
                if not f:
                    continue
                if f[0] == "chain":
                    header = f
                    tname, tpos = f[2], int(f[5])
                    qname, qsize, qstrand, qpos = f[7], int(f[8]), f[9], int(f[10])
                    continue
                size = int(f[0])
                self.blocks[tname].append((tpos, tpos + size, qname, qpos, qstrand, qsize))
                if len(f) == 3:
                    tpos += size + int(f[1])
                    qpos += size + int(f[2])
        for k in self.blocks:
            self.blocks[k].sort()
        self.starts = {k: [b[0] for b in v] for k, v in self.blocks.items()}

    def lift(self, chrom, pos1):
        """(chrom, pos1, strand) on the target, or None when unaligned or ambiguous."""
        blocks = self.blocks.get(str(chrom))
        if not blocks:
            return None
        p0 = int(pos1) - 1
        i = bisect.bisect_right(self.starts[str(chrom)], p0)
        hits = []
        j = i - 1
        while j >= 0 and len(hits) < 3:
            ts, te, qn, qs, strand, qsize = blocks[j]
            if ts <= p0 < te:
                q0 = qs + (p0 - ts)
                if strand == "-":
                    q0 = qsize - q0 - 1
                hits.append((qn, q0 + 1, strand))
            if te < p0 - 5_000_000:  # blocks are sorted by start; long blocks are rare
                break
            j -= 1
        if len(set(hits)) != 1:
            return None
        return hits[0]


def lift_sites(df: pd.DataFrame, chain_paths) -> tuple[pd.DataFrame, dict]:
    """Carry site positions (and alleles) through one or more chain files; drop unaligned or ambiguous sites."""
    chains = [Chain(p) for p in chain_paths]
    rows, lost = [], 0
    for rec in df.itertuples(index=False):
        chrom, pos, strand = rec.chrom, rec.pos, "+"
        for ch in chains:
            res = ch.lift(chrom, pos)
            if res is None:
                chrom = None
                break
            chrom, pos, s = res
            strand = "+" if s == strand else "-"
        if chrom is None:
            lost += 1
            continue
        d = rec._asdict()
        d.update(lift_chrom=chrom, lift_pos=pos, lift_strand=strand)
        rows.append(d)
    out = pd.DataFrame(rows)
    return out, {"lifted": len(out), "not_lifted": lost}


def maize_chain_files(target: str, models_dir=None) -> list[Path]:
    base = _models_dir(models_dir) / "resources" / "maize"
    v3v4 = base / "AGPv3_to_B73_RefGen_v4.chain.gz"
    v4v5 = base / "B73_RefGen_v4_to_Zm-B73-REFERENCE-NAM-5.0.chain.gz"
    if target == "v4":
        return [v3v4]
    if target == "v5":
        return [v3v4, v4v5]
    return []
