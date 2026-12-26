"""Real frozen values reformatted into uploads; synthetic negatives are labelled."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cropmetacast.conversion import RAW_T, GRID, v4_v5_map, panel_alleles
from cropmetacast.inspector import inspect_file, read_input, InputError
from cropmetacast.config import data_dir


@pytest.fixture(scope="session")
def real_uploads(tmp_path_factory):
    if data_dir() is None:
        pytest.skip("real-format fixtures are built from the public CUBIC panel matrices (CROPMETACAST_DATA)")
    root = tmp_path_factory.mktemp("inspector_real_formats")
    with np.load(RAW_T, allow_pickle=True) as z:
        ids = z["ids"][:3].astype(str)
        genes = z["gene_names"].astype(str)
        logt = z["T"][:3].astype(float)
        counts = z["est_counts"][:3].astype(float)
    with np.load(GRID, allow_pickle=False) as z:
        lookup = {str(x): i for i, x in enumerate(z["ids"])}
        markers = z["marker_names"][:24].astype(str)
        g = z["G"][[lookup[x] for x in ids], :24]
    fixtures = {}
    def save_table(name, frame, *, sep=",", comment=None, encoding="utf-8-sig", suffix="csv"):
        path = root / f"{name}.{suffix}"
        with path.open("w", encoding=encoding, newline="") as fh:
            if comment:
                fh.write(comment + "\n")
            frame.to_csv(fh, sep=sep, index=True)
        fixtures[name] = path
        return path
    small = pd.DataFrame(np.expm1(logt[:, :80]), index=ids, columns=genes[:80])
    small.index.name = "样本编号"
    save_table("csv_bom", small, comment="# value_type=TPM")
    save_table("tsv", small, sep="\t", suffix="tsv", comment="# value_type=TPM")
    save_table("txt_semicolon", small, sep=";", suffix="txt", comment="# value_type=TPM")
    save_table("txt_pipe", small, sep="|", suffix="txt", comment="# value_type=TPM")
    save_table("txt_space", small, sep=" ", suffix="txt", comment="# value_type=TPM")
    save_table("txt_caret", small, sep="^", suffix="txt", comment="# value_type=TPM")
    save_table("csv_transposed", small.T, comment="# value_type=TPM")
    save_table("chinese_gb18030", small, encoding="gb18030", comment="# value_type=TPM")
    save_table("log1p", pd.DataFrame(logt[:, :80], index=ids, columns=genes[:80]), comment="# value_type=log1p TPM")
    save_table("log2p1", pd.DataFrame(logt[:, :80]/np.log(2), index=ids, columns=genes[:80]), comment="# value_type=log2(TPM+1)")
    save_table("counts", pd.DataFrame(np.rint(counts[:, :80]), index=ids, columns=genes[:80]))
    save_table("fpkm_declared", small, comment="# value_type=FPKM")
    save_table("missing_40pct", pd.DataFrame(np.expm1(logt[:, :int(.6*len(genes))]), index=ids, columns=genes[:int(.6*len(genes))]), comment="# value_type=TPM")
    save_table("full_tpm", pd.DataFrame(np.expm1(logt[:1]), index=ids[:1], columns=genes))
    gene_only = small.copy(); gene_only.columns = [x.split("_T")[0] for x in gene_only.columns]
    save_table("gene_v5", gene_only, comment="# value_type=TPM")
    inverse = {targets[0]: source for source, targets in v4_v5_map().items() if len(targets) == 1}
    chosen = [j for j, name in enumerate(genes) if name.split("_T")[0] in inverse][:40]
    save_table("gene_v4", pd.DataFrame(np.expm1(logt[:, chosen]), index=ids, columns=[inverse[genes[j].split("_T")[0]] for j in chosen]), comment="# value_type=TPM")
    xlsx = root / "real.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame().to_excel(writer, sheet_name="空白", index=False)
        small.to_excel(writer, sheet_name="表达数据")
    fixtures["xlsx"] = xlsx
    cover=root/"cover.xlsx"
    with pd.ExcelWriter(cover,engine="openpyxl") as writer:
        pd.DataFrame({"使用说明":["此页为说明文字，请读取表达页。"]}).to_excel(writer,sheet_name="说明",index=False)
        small.to_excel(writer,sheet_name="表达数据")
    fixtures["xlsx_cover"]=cover
    for name, kwargs in {
        "npz_t": dict(T=logt[:, :80], gene_names=genes[:80], value_type="log1p TPM"),
        "npz_g": dict(G=g, marker_names=markers),
        "npz_gt": dict(T=logt[:, :80], gene_names=genes[:80], G=g, marker_names=markers, value_type="log1p TPM"),
        "npz_counts_lengths": dict(T=counts[:, :80], gene_names=genes[:80], value_type="counts", lengths=np.arange(80)+500),
    }.items():
        path = root / f"{name}.npz"; np.savez(path, ids=ids, **kwargs); fixtures[name] = path
    save_table("dosage012", pd.DataFrame(g, index=ids, columns=markers))
    save_table("dosage101", pd.DataFrame(g-1, index=ids, columns=markers))
    pairs, _ = panel_alleles()
    assert all(m in pairs for m in markers), "run conversion.build_allele_reference() before tests"
    refs, alts = zip(*(pairs[m] for m in markers))
    vcf = "##fileformat=VCFv4.2\n##reference=AGPv3\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids) + "\n"
    hap = "\t".join(["rs#","alleles","chrom","pos","strand","assembly#","center","protLSID","assayLSID","panelLSID","QCcode",*ids]) + "\n"
    nucleotides = np.empty(g.shape, dtype="U2")
    for j, marker in enumerate(markers):
        chrom, pos = marker.split("_")
        gt = ["./." if np.isnan(x) else ["0/0", "0/1", "1/1"][int(x)] for x in g[:, j]]
        vcf += "\t".join([chrom,pos,marker,refs[j],alts[j],".","PASS",".","GT",*gt]) + "\n"
        nt = ["NN" if np.isnan(x) else [refs[j]*2, refs[j]+alts[j], alts[j]*2][int(x)] for x in g[:, j]]
        nucleotides[:, j] = nt
        hap += "\t".join([marker,refs[j]+"/"+alts[j],chrom,pos,"+","AGPv3","NA","NA","NA","NA","NA",*nt]) + "\n"
    for name, text, suffix, compress in [("vcf",vcf,"vcf",False),("vcfgz",vcf,"vcf.gz",True),("hapmap",hap,"hmp.txt",False),("hapmapgz",hap,"hmp.gz",True)]:
        path = root/f"{name}.{suffix}"
        if compress:
            with gzip.open(path,"wt",encoding="utf-8") as fh: fh.write(text)
        else: path.write_text(text, encoding="utf-8")
        fixtures[name]=path
    save_table("nucleotides", pd.DataFrame(nucleotides,index=ids,columns=markers))
    plinkraw = root / "plink.raw"
    df = pd.DataFrame({"FID": ids, "IID": ids, "PAT":0, "MAT":0, "SEX":0, "PHENOTYPE":-9})
    for j, marker in enumerate(markers): df[marker+"_"+alts[j]] = g[:, j]
    df.to_csv(plinkraw, sep=" ", index=False, encoding="utf-8-sig", na_rep="NA"); fixtures["plink_raw"] = plinkraw
    prefix=root/"plink"
    pd.DataFrame([[m.split("_")[0],m,0,m.split("_")[1],a,b] for m,a,b in zip(markers,alts,refs)]).to_csv(prefix.with_suffix(".bim"),sep="\t",index=False,header=False,encoding="utf-8")
    pd.DataFrame([[x,x,0,0,0,-9] for x in ids]).to_csv(prefix.with_suffix(".fam"),sep="\t",index=False,header=False,encoding="utf-8")
    payload=bytearray(b"\x6c\x1b\x01")
    for col in g.T:
        codes=[1 if np.isnan(x) else {0:3,1:2,2:0}[int(x)] for x in col]
        payload.append(sum(c << (2*i) for i,c in enumerate(codes)))
    prefix.with_suffix(".bed").write_bytes(payload); fixtures["plink_bed"]=prefix.with_suffix(".bed")
    panel=root/"panel.txt"; panel.write_text("\n".join(ids),encoding="utf-8"); fixtures["panel_ids"]=panel
    # Synthetic negative identifiers only; numeric values retain real training values.
    for name, names in {"rice":[f"LOC_Os01g{i:05d}" for i in range(80)],"tomato":[f"Solyc01g{i:06d}" for i in range(80)],"sorghum":[f"Sobic.001G{i:06d}" for i in range(80)],"wheat":[f"TraesCS1A02G{i:06d}" for i in range(80)],"arabidopsis":[f"AT1G{i:05d}" for i in range(80)],"random_names":[f"random_{i}" for i in range(80)]}.items():
        frame=small.copy(); frame.columns=names
        if name=="random_names":
            # Labelled synthetic software negative, never model evaluation data.
            frame.iloc[:,:]=np.random.default_rng(20261023).normal(size=frame.shape)
        save_table(name,frame)
    empty=root/"empty.txt"; empty.write_text("",encoding="utf-8"); fixtures["empty"]=empty
    broken=root/"broken.xlsx"; broken.write_text("labelled synthetic corrupt workbook",encoding="utf-8"); fixtures["broken_xlsx"]=broken
    bundle={"paths": fixtures, "ids": ids, "genes": genes, "logt":logt, "G":g, "markers":markers, "root":root, "inspection_results":[]}
    yield bundle
    if bundle["inspection_results"]:
        results=bundle["inspection_results"]
        report={"n_fixtures":len(results),"n_correct":sum(r["correct"] for r in results),"accuracy":sum(r["correct"] for r in results)/len(results),"fixtures":results}
        root.mkdir(parents=True,exist_ok=True)
        (root/"inspector_fixture_results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        summary={"n_fixtures":len(results),"n_passed":report["n_correct"],"accuracy":report["accuracy"],
                 "real_training_derived_count":sum(r["source"]=="frozen training subset/format" for r in results),
                 "negatives_count":sum(r["source"]=="labelled synthetic negative" for r in results),
                 "supported_namespaces":["B73_v5","B73_v4","B73_v3_detection_only","marker_position","rice_detection_only","sorghum_detection_only","tomato_detection_only","wheat_detection_only","arabidopsis_detection_only"],
                 "deviations":["To respect the ~3GB memory budget, requests are rejected when the text matrix exceeds 256000000 bytes, the uploaded NPZ after decompression exceeds 800000000 bytes, or VCF/HapMap exceeds 150000000 matrix cells, requiring batching by sample or pre-extraction of the exact grid; support for arbitrary file sizes is not guaranteed."],
                 "allele_orientation":"All source HapMap data is available offline; input with allele information is aligned to reference, while pure dosage input direction is unverified and triggers a WARN."}
        (root/"inspector_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")


CASES = [
    ("csv_bom","B73_v5"),("tsv","B73_v5"),("txt_semicolon","B73_v5"),("txt_pipe","B73_v5"),("txt_space","B73_v5"),("txt_caret","B73_v5"),
    ("csv_transposed","B73_v5"),("chinese_gb18030","B73_v5"),("log1p","B73_v5"),("log2p1","B73_v5"),("counts","B73_v5"),
    ("fpkm_declared","B73_v5"),("missing_40pct","B73_v5"),("full_tpm","B73_v5"),("gene_v5","B73_v5"),("gene_v4","B73_v4"),
    ("xlsx","B73_v5"),("xlsx_cover","B73_v5"),("npz_t","B73_v5"),("npz_g","marker_position"),("npz_gt","B73_v5"),("npz_counts_lengths","B73_v5"),
    ("dosage012","marker_position"),("dosage101","marker_position"),("vcf","marker_position"),("vcfgz","marker_position"),
    ("hapmap","marker_position"),("hapmapgz","marker_position"),("nucleotides","marker_position"),("plink_raw","marker_position"),
    ("plink_bed","marker_position"),("panel_ids","unknown"),("rice","rice"),("tomato","tomato"),("sorghum","sorghum"),
    ("wheat","wheat"),("arabidopsis","arabidopsis"),("random_names","unknown")]


@pytest.mark.parametrize("name,expected", CASES)
def test_inspector_real_formats(real_uploads,name,expected):
    result=inspect_file(real_uploads["paths"][name])
    expected_status="REFUSE" if name in {"rice","tomato","sorghum","wheat","arabidopsis","random_names"} else "OK/WARN"
    correct=result.get("id_namespace")==expected and (result["status"]=="REFUSE" if expected_status=="REFUSE" else result["status"] in {"OK","WARN"})
    real_uploads["inspection_results"].append({"fixture":name,"path":str(real_uploads["paths"][name]),"expected_namespace":expected,"observed_namespace":result.get("id_namespace"),"expected_status":expected_status,"observed_status":result["status"],"correct":correct,"source":"labelled synthetic negative" if expected_status=="REFUSE" else "frozen training subset/format"})
    assert result.get("id_namespace")==expected, result
    assert result["n_samples"]==(1 if name=="full_tpm" else 3)
    assert result["status"]=="REFUSE" if name in {"rice","tomato","sorghum","wheat","arabidopsis","random_names"} else result["status"] in {"OK","WARN"}
    assert len(json.dumps(result,ensure_ascii=False))<6000
    assert result["evidence"]


@pytest.mark.parametrize("name",["empty","broken_xlsx"])
def test_broken_files_are_chinese_refusals(real_uploads,name):
    result=inspect_file(real_uploads["paths"][name])
    real_uploads["inspection_results"].append({"fixture":name,"path":str(real_uploads["paths"][name]),"expected_status":"REFUSE","observed_status":result["status"],"correct":result["status"]=="REFUSE","source":"labelled synthetic negative"})
    assert result["status"]=="REFUSE"
    assert result["reasons"]


def test_orientation_sheets_and_coverage(real_uploads):
    paths=real_uploads["paths"]
    assert inspect_file(paths["csv_transposed"])["orientation"]=="features_by_samples"
    result=inspect_file(paths["xlsx"])
    assert result["sheets"]==["空白","表达数据"]
    assert result["selected_sheet"]=="表达数据"
    cover=inspect_file(paths["xlsx_cover"])
    assert cover["selected_sheet"]=="表达数据" and cover["skipped_sheets"][0]["sheet"]=="说明"
    assert inspect_file(paths["missing_40pct"])["coverage"]==pytest.approx(.6, abs=3e-5)
    assert inspect_file(paths["nucleotides"])["genotype_coding"]=="nucleotides"


@pytest.mark.parametrize("name",["vcf","vcfgz","hapmap","hapmapgz","plink_raw","plink_bed","dosage012"])
def test_genotype_parser_preserves_real_values(real_uploads,name):
    parsed=read_input(real_uploads["paths"][name])
    np.testing.assert_allclose(parsed.values,real_uploads["G"],equal_nan=True)


def test_untrusted_npz_never_unpickles(tmp_path):
    path=tmp_path/"object.npz"
    np.savez(path,ids=np.array(["MG_50"],dtype=object),T=np.ones((1,1)),gene_names=np.array(["Zm00001eb000010_T001"]))
    assert inspect_file(path)["status"]=="REFUSE"


def test_duplicate_ids_refused(real_uploads,tmp_path):
    path=tmp_path/"duplicate.csv"
    pd.DataFrame([[1],[2]],index=["same","same"],columns=[real_uploads["genes"][0]]).to_csv(path,encoding="utf-8-sig")
    assert inspect_file(path)["status"]=="REFUSE"
