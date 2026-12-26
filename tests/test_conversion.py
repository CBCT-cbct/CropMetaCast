import numpy as np
import pandas as pd
import pytest
from cropmetacast.config import data_dir

from cropmetacast.inspector import InputError
from cropmetacast.conversion import prepare_input,reference_t_ids,reference_g_ids,panel_alleles,replicate_grid_selection,GRID,marker_to_v3,_lift_inverse
from cropmetacast.inspector import InputData
from cropmetacast.config import DATA_ROOT, RESOURCES_DIR
from test_inspector import real_uploads


def test_tpm_and_log_conversions_match(real_uploads):
    for name in ("csv_bom","log1p","log2p1","npz_t"):
        result=prepare_input(real_uploads["paths"][name],allow_panel_lookup=False)
        np.testing.assert_allclose(result["T"][:,:80],real_uploads["logt"][:,:80],rtol=1e-12,atol=1e-14)
        assert result["G"] is None
        assert result["T"].shape==(3,39756)


def test_counts_require_lengths(real_uploads):
    with pytest.raises(InputError,match="length"):
        prepare_input(real_uploads["paths"]["counts"],allow_panel_lookup=False)
    result=prepare_input(real_uploads["paths"]["npz_counts_lengths"],allow_panel_lookup=False)
    np.testing.assert_allclose(np.nansum(np.expm1(result["T"]),axis=1),1e6,rtol=1e-12)


def test_fpkm_not_silently_tpm(real_uploads):
    with pytest.raises(InputError,match="FPKM"):
        prepare_input(real_uploads["paths"]["fpkm_declared"])


@pytest.mark.parametrize("name",["vcf","vcfgz","hapmap","hapmapgz","plink_raw","plink_bed","nucleotides"])
def test_reference_alleles_and_dosages(real_uploads,name):
    out=prepare_input(real_uploads["paths"][name])
    np.testing.assert_allclose(out["G"][:,:24],real_uploads["G"],equal_nan=True)
    assert not any("direction unverified" in w for w in out["warnings"])


def test_unannotated_dosage_warns(real_uploads):
    out=prepare_input(real_uploads["paths"]["dosage012"])
    assert any("direction unverified" in w for w in out["warnings"])


def test_reversed_alleles_flip(real_uploads,tmp_path):
    pair,_=panel_alleles(); markers=real_uploads["markers"]
    path=tmp_path/"reversed.npz"
    np.savez(path,ids=real_uploads["ids"],marker_names=markers,G=2-real_uploads["G"],ref=np.array([pair[m][1] for m in markers]),alt=np.array([pair[m][0] for m in markers]),assembly="AGPv3")
    out=prepare_input(path)
    np.testing.assert_allclose(out["G"][:,:24],real_uploads["G"],equal_nan=True)
    assert any("Flipped" in w for w in out["warnings"])


def test_panel_lookup_exact(real_uploads):
    out=prepare_input(real_uploads["paths"]["panel_ids"])
    assert out["coverage_t"]==out["coverage_g"]==1.
    np.testing.assert_array_equal(out["T"],real_uploads["logt"])
    np.testing.assert_array_equal(out["G"][:,:24],real_uploads["G"])


def test_uploaded_genotypes_not_overridden_by_lookup(real_uploads):
    out=prepare_input(real_uploads["paths"]["npz_gt"])
    assert out["coverage_g"]==24/90256
    assert np.isnan(out["G"][:,24:]).all()


def test_separate_genotype_alignment(real_uploads,tmp_path):
    path=tmp_path/"shuffled.npz"
    np.savez(path,ids=real_uploads["ids"][::-1],marker_names=real_uploads["markers"],G=real_uploads["G"][::-1])
    out=prepare_input(real_uploads["paths"]["npz_t"],genotype_path=path)
    np.testing.assert_array_equal(out["G"][:,:24],real_uploads["G"])
    np.savez(path,ids=np.array(["other"]),marker_names=real_uploads["markers"],G=real_uploads["G"][:1])
    with pytest.raises(InputError,match="sample IDs must correspond"):
        prepare_input(real_uploads["paths"]["npz_t"],genotype_path=path)


def test_isoform_not_copied_and_duplicates_not_aggregated(tmp_path):
    gene=reference_t_ids()[0].split("_T")[0]
    path=tmp_path/"isoform.npz"
    np.savez(path,ids=np.array(["external"]),gene_names=np.array([gene+"_T999"]),T=np.array([[1.]]),value_type="TPM")
    out=prepare_input(path,allow_panel_lookup=False)
    assert out["coverage_t"]==0
    np.savez(path,ids=np.array(["external"]),gene_names=np.array([gene,reference_t_ids()[0]]),T=np.array([[1.,2.]]),value_type="TPM")
    with pytest.raises(InputError,match="Multiple input"):
        prepare_input(path,allow_panel_lookup=False)


def test_v4_and_gene_level_mapping(real_uploads):
    out=prepare_input(real_uploads["paths"]["gene_v4"],allow_panel_lookup=False)
    assert out["coverage_t"]>0
    out=prepare_input(real_uploads["paths"]["gene_v5"],allow_panel_lookup=False)
    np.testing.assert_allclose(out["T"][:,:80],real_uploads["logt"][:,:80],atol=1e-14)
    assert any("representative transcript" in x for x in out["warnings"])


def test_unknown_tissue_provenance(real_uploads):
    out=prepare_input(real_uploads["paths"]["npz_g"],{"tissue":"mature kernel"})
    assert out["tissue"]=="mature kernel" and not out["tissue_explicit"]
    out=prepare_input(real_uploads["paths"]["npz_g"],tissue="root")
    assert out["tissue"]=="root" and out["tissue_explicit"]


@pytest.mark.skipif(data_dir() is None, reason="needs the public CUBIC panel matrices (CROPMETACAST_DATA)")
def test_dense_rule_on_real_reference_rows():
    with np.load(GRID,allow_pickle=False) as z:
        samples=z["ids"].astype(str).tolist()
        markers=z["marker_names"][:64].astype(str).tolist()
        g=z["G"][:,:64]
    result=replicate_grid_selection(InputData(samples,markers,g,"G",{"assembly":"AGPv3"}))
    assert result["replicated"]
    assert result["selected_indices"]==set(range(64))


def test_inverse_chain_real_block_roundtrip():
    import gzip
    chain=RESOURCES_DIR/"AGPv3_to_B73_RefGen_v4.chain.gz"
    with gzip.open(chain,"rt",encoding="utf-8") as fh:
        header=next(line for line in fh if line.startswith("chain ")).split()
        size=int(next(fh).split()[0])
    tc,ts,qc,qsz,qs,qstart=header[2],int(header[5]),header[7],int(header[8]),header[9],int(header[10])
    qbase=qstart if qs=="+" else qsz-qstart-1
    lifted=_lift_inverse(qc,qbase+1,chain)
    assert lifted==(tc.removeprefix("chr"),ts+1,1 if qs=="+" else -1)
    actual=marker_to_v3(f"{qc.removeprefix('chr')}_{qbase+1}","B73 v4")
    assert actual==(f"{tc.removeprefix('chr')}_{ts+1}",1 if qs=="+" else -1)


def test_disabled_lookup_and_conflicting_species(real_uploads,tmp_path):
    with pytest.raises(InputError,match="disabled"):
        prepare_input(real_uploads["paths"]["panel_ids"],allow_panel_lookup=False)
    path=tmp_path/"rice_g.npz"
    np.savez(path,ids=real_uploads["ids"],G=real_uploads["G"],marker_names=real_uploads["markers"],species="Oryza sativa")
    with pytest.raises(InputError,match="species"):
        prepare_input(path,species="Zea mays")


def test_allele_cache_tamper_refused(tmp_path,monkeypatch):
    import shutil
    import cropmetacast.conversion as conversion
    cache=tmp_path/"grid_alleles.npz"
    manifest=tmp_path/"grid_alleles.json"
    shutil.copyfile(conversion.ALLELE_CACHE,cache)
    shutil.copyfile(conversion.ALLELE_MANIFEST,manifest)
    monkeypatch.setattr(conversion,"ALLELE_CACHE",cache)
    monkeypatch.setattr(conversion,"ALLELE_MANIFEST",manifest)
    assert len(conversion.panel_alleles()[0])==90256
    with cache.open("ab") as fh:
        fh.write(b"labelled synthetic tamper test")
    with pytest.raises(InputError,match="hash"):
        conversion.panel_alleles()


def test_conversion_metadata_is_compact_and_explicit(real_uploads):
    import json
    out=prepare_input(real_uploads["paths"]["log2p1"],allow_panel_lookup=False)
    meta=out["conversion_metadata"]
    assert meta["input_value_type"]=="log2(TPM+1)"
    assert meta["output_T_value_type"]=="log1p TPM"
    assert not meta["panel_lookup_used"]
    assert len(json.dumps(meta))<3000


def test_npz_coordinate_array_resolves_arbitrary_marker_names(real_uploads,tmp_path):
    path=tmp_path/"coordinate_array.npz"
    markers=real_uploads["markers"]
    np.savez(path,ids=real_uploads["ids"],G=real_uploads["G"],marker_names=np.array([f"rs{i}" for i in range(len(markers))]),
             chrom_pos=np.array([list(map(int,m.split("_"))) for m in markers]),assembly="AGPv3")
    out=prepare_input(path)
    np.testing.assert_array_equal(out["G"][:,:24],real_uploads["G"])
