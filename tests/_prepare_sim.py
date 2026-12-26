"""Small simulated genomes, reads and transcripts for the tests of cropmetacast.prepare."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

BASES = np.array(list("ACGT"))
COMP = str.maketrans("ACGT", "TGCA")


def random_seq(rng, n):
    return "".join(rng.choice(BASES, n))


def revcomp(s):
    return s.translate(COMP)[::-1]


def write_fasta(path, seqs: dict, width=60):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as fh:
        for name, s in seqs.items():
            fh.write(f">{name}\n")
            for i in range(0, len(s), width):
                fh.write(s[i:i + width] + "\n")


def make_genome(rng, sizes={"chr01": 60000, "chr02": 40000}):
    return {c: random_seq(rng, n) for c, n in sizes.items()}


def make_sites(rng, genome, per_chrom=120, spacing=250):
    sites = []
    for c, s in genome.items():
        pos = np.arange(600, len(s) - 600, spacing)
        pos = np.sort(rng.choice(pos, size=min(per_chrom, len(pos)), replace=False))
        for p in pos:
            ref = s[p - 1]
            alt = rng.choice([b for b in "ACGT" if b != ref])
            sites.append((f"{c}_{p}", c, int(p), ref, alt))
    return sites


def haplotypes(genome, sites, dosage: dict):
    """Two haplotypes per chromosome with ALT at sites by dosage (0, 1 or 2) keyed by site id."""
    h1 = {c: list(s) for c, s in genome.items()}
    h2 = {c: list(s) for c, s in genome.items()}
    for sid, c, p, ref, alt in sites:
        d = dosage[sid]
        if d >= 1:
            h1[c][p - 1] = alt
        if d == 2:
            h2[c][p - 1] = alt
    return {c: "".join(v) for c, v in h1.items()}, {c: "".join(v) for c, v in h2.items()}


def simulate_pe(rng, haps, coverage, path1, path2, read_len=100, frag=300, frag_sd=30, err=0.003, prefix="r"):
    total = sum(len(s) for s in haps[0].values())
    n_pairs = int(coverage * total / (2 * read_len))
    chroms = list(haps[0])
    weights = np.array([len(haps[0][c]) for c in chroms], float)
    weights /= weights.sum()
    q = "I" * read_len
    with gzip.open(path1, "wt") as f1, gzip.open(path2, "wt") as f2:
        for i in range(n_pairs):
            c = chroms[rng.choice(len(chroms), p=weights)]
            s = haps[rng.integers(2)][c]
            L = int(np.clip(rng.normal(frag, frag_sd), read_len + 20, 3 * frag))
            start = rng.integers(0, len(s) - L)
            fragment = s[start:start + L]
            if rng.random() < 0.5:
                fragment = revcomp(fragment)
            r1, r2 = fragment[:read_len], revcomp(fragment)[:read_len]
            r1, r2 = _errors(rng, r1, err), _errors(rng, r2, err)
            f1.write(f"@{prefix}{i}/1\n{r1}\n+\n{q}\n")
            f2.write(f"@{prefix}{i}/2\n{r2}\n+\n{q}\n")
    return n_pairs


def _errors(rng, read, err):
    if err <= 0:
        return read
    arr = list(read)
    for j in np.nonzero(rng.random(len(arr)) < err)[0]:
        arr[j] = rng.choice([b for b in "ACGT" if b != arr[j]])
    return "".join(arr)


def simulate_transcript_reads(rng, transcripts: dict, tpm_true: dict, n_pairs, path1, path2, read_len=75, frag=200, frag_sd=20):
    names = list(transcripts)
    lengths = np.array([len(transcripts[n]) for n in names], float)
    tpm = np.array([tpm_true[n] for n in names], float)
    eff = np.maximum(lengths - frag + 1, 1)
    p = tpm * eff
    p /= p.sum()
    counts = rng.multinomial(n_pairs, p)
    q = "I" * read_len
    pairs = []
    for n, cnt in zip(names, counts):
        s = transcripts[n]
        for _ in range(cnt):
            L = int(np.clip(rng.normal(frag, frag_sd), read_len + 10, len(s)))
            start = rng.integers(0, len(s) - L + 1)
            fr = s[start:start + L]
            pairs.append((fr[:read_len], revcomp(fr)[:read_len]))
    order = rng.permutation(len(pairs))  # reads in random order, as from a sequencer
    with gzip.open(path1, "wt") as f1, gzip.open(path2, "wt") as f2:
        for k, i in enumerate(order):
            a, b = pairs[i]
            f1.write(f"@t{k}/1\n{a}\n+\n{q}\n")
            f2.write(f"@t{k}/2\n{b}\n+\n{q}\n")
    return dict(zip(names, counts))


def read_vcf_gt(path):
    """{sample: {id: dosage or None}} and the record list."""
    samples, out, records = [], {}, []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            f = line.rstrip("\n").split("\t")
            if line.startswith("#CHROM"):
                samples = f[9:]
                out = {s: {} for s in samples}
                continue
            records.append(f[:5])
            for s, v in zip(samples, f[9:]):
                gt = v.split(":")[0]
                out[s][f[2]] = None if "." in gt else sum(int(x) for x in gt.replace("|", "/").split("/"))
    return out, records
