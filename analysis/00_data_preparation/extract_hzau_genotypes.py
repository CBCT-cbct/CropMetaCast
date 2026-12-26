"""Extract a thinned SNP dosage matrix for the 529 HZAU rice accessions from RiceVarMap v2
rice4k_geno_no_del.vcf.gz (2026-11-12). Genotype-only data preparation; reads
no metabolite or expression data.

Rules (fixed before any rice transfer analysis):
- samples: the 529 accessions listed in RiceVarMap phenos.csv (id_name, C/W IDs), VCF column order kept;
- variants: chr01-chr12, biallelic SNPs (single-base REF and ALT);
- per-SNP filters computed in the 529: call rate >= 0.90 and minor allele frequency >= 0.05;
- thinning: genome split into 5-kb windows; keep the first SNP in each window that passes the filters;
- coding: ALT allele dosage 0/1/2, missing -1 (int8).
"""
import gzip, io, os, sys, json, hashlib, time, zlib, struct
import numpy as np, pandas as pd

VCF = sys.argv[1]
PHENOS = sys.argv[2]
OUT = os.path.dirname(os.path.abspath(__file__))
WIN = 5000
MIN_CALL, MIN_MAF = 0.90, 0.05
BAD_BLOCKS = []


def bgzf_lines(path):
    """Yield complete lines from a BGZF file block by block. A block whose CRC32 or size check
    fails is skipped together with the partial lines on either side of it, and recorded."""
    buf = b""
    skip_to_newline = False
    MAGIC = b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00"
    with open(path, "rb", buffering=1 << 24) as f:
        off = 0
        while True:
            if f.tell() != off:
                f.seek(off)
            hdr = f.read(18)
            if len(hdr) < 18:
                break
            ok = hdr[:16] == MAGIC
            if ok:
                bsize = struct.unpack("<H", hdr[16:18])[0] + 1
                rest = f.read(bsize - 18)
                if len(rest) < 8:
                    break
                cdata, crc, isize = rest[:-8], *struct.unpack("<II", rest[-8:])
                try:
                    data = zlib.decompress(cdata, -15)
                    ok = (zlib.crc32(data) & 0xffffffff) == crc and len(data) == isize
                except zlib.error:
                    ok = False
            if not ok:
                # resynchronise at the next BGZF block header
                f.seek(off + 1)
                scan, pos = b"", off + 1
                nxt = -1
                while nxt < 0:
                    chunk = f.read(1 << 24)
                    if not chunk:
                        break
                    scan = scan[-15:] + chunk
                    j = scan.find(MAGIC)
                    if j >= 0:
                        nxt = pos - (len(scan) - len(chunk)) + j
                    pos += len(chunk)
                BAD_BLOCKS.append(dict(offset=off, resume=nxt, skipped_bytes=(nxt - off) if nxt >= 0 else None))
                k = buf.rfind(b"\n")
                buf = buf[:k + 1] if k >= 0 else b""
                skip_to_newline = True
                if nxt < 0:
                    break
                off = nxt
                continue
            if skip_to_newline:
                k = data.find(b"\n")
                if k < 0:
                    off += bsize
                    continue
                data = data[k + 1:]
                skip_to_newline = False
            buf += data
            k = buf.rfind(b"\n")
            if k >= 0:
                for ln in buf[:k + 1].split(b"\n")[:-1]:
                    yield ln + b"\n"
                buf = buf[k + 1:]
            off += bsize


def main():
    t0 = time.time()
    keep_ids = list(pd.read_csv(PHENOS).id_name.astype(str))
    fh = bgzf_lines(VCF)
    samples = None
    for line in fh:
        if line.startswith(b"#CHROM"):
            samples = line.rstrip(b"\n").decode().split("\t")[9:]
            break
    pos_of = {s: i for i, s in enumerate(samples)}
    idx = np.array(sorted(pos_of[s] for s in keep_ids if s in pos_of))
    sel_ids = [samples[i] for i in idx]
    n_all = len(samples)
    o1, o2 = 4 * idx, 4 * idx + 2
    rows, info = [], []
    last_key = None
    n_lines = n_parsed = n_fixed_fail = 0
    for line in fh:
        n_lines += 1
        p1 = line.find(b"\t"); p2 = line.find(b"\t", p1 + 1)
        chrom = line[:p1]
        pos = int(line[p1 + 1:p2])
        key = (chrom, pos // WIN)
        if key == last_key:
            continue
        parts = line.split(b"\t", 9)
        ref, alt = parts[3], parts[4]
        if len(ref) != 1 or len(alt) != 1:
            continue
        gt = parts[9].rstrip(b"\r\n")
        n_parsed += 1
        if len(gt) != 4 * n_all - 1:
            n_fixed_fail += 1
            continue
        a = np.frombuffer(gt, dtype=np.uint8)
        x1, x2 = a[o1], a[o2]
        miss = (x1 == 46) | (x2 == 46)
        d = (x1 == 49).astype(np.int8) + (x2 == 49).astype(np.int8)
        call = 1.0 - miss.mean()
        if call < MIN_CALL:
            continue
        af = d[~miss].mean() / 2.0
        maf = min(af, 1 - af)
        if maf < MIN_MAF:
            continue
        d[miss] = -1
        rows.append(d)
        info.append((chrom.decode(), pos, parts[2].decode(), ref.decode(), alt.decode(), round(call, 4), round(maf, 4)))
        last_key = key
        if len(rows) % 10000 == 0:
            print(f"{len(rows)} SNPs kept, {n_lines} lines read, {time.time() - t0:.0f} s", flush=True)
    G = np.vstack(rows).T  # samples x SNPs
    np.save(os.path.join(OUT, "geno529_dosage_int8.npy"), G)
    pd.DataFrame(info, columns=["chrom", "pos", "id", "ref", "alt", "call_rate", "maf"]).to_csv(os.path.join(OUT, "geno529_snps.csv"), index=False)
    pd.Series(sel_ids, name="accession").to_csv(os.path.join(OUT, "geno529_samples.csv"), index=False)
    sha = {f: hashlib.sha256(open(os.path.join(OUT, f), "rb").read()).hexdigest()
           for f in ["geno529_dosage_int8.npy", "geno529_snps.csv", "geno529_samples.csv", "extract_geno529.py"]}
    summ = dict(vcf=VCF, vcf_samples=n_all, kept_samples=len(sel_ids), missing_requested=sorted(set(keep_ids) - set(sel_ids)),
                lines_read=n_lines, lines_parsed=n_parsed, fixed_width_failures=n_fixed_fail, snps_kept=G.shape[1],
                window_bp=WIN, min_call=MIN_CALL, min_maf=MIN_MAF, missing_fraction=float((G < 0).mean()),
                bad_bgzf_blocks=len(BAD_BLOCKS), bad_block_offsets=BAD_BLOCKS[:200],
                seconds=round(time.time() - t0), sha256=sha)
    json.dump(summ, open(os.path.join(OUT, "geno529_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "sha256"}))


if __name__ == "__main__":
    main()
