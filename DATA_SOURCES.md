# Data sources and access

PlantMPA v1.0 accompanies *Metabolite predictability in crops follows SNP heritability and matched transcriptomes* by Hechen Li, Quanlong Liu, Nan Yang, Shaobo Gao, Shengyu Wang, Nan Ma, Haozhe Hu, Jiahao Liao, Jiale Han, Zhuolin Li, Ruohan Bi, Jiaze Ma, Shicheng Yang, Jiayue Qi, Xianghong Wu, Le Wang, Min Yuan and Guang Hao. [Software guide](README.md) · [Analysis scripts](analysis/README.md)

Please cite the studies that generated the data you use. Supplementary Data 1, Table 1 gives the tissue, growth stage, line counts, experimental platforms and filters. In that table, G denotes genotypes, T transcript abundance and M metabolite measurements.

## Sweet corn validation panel

[Li et al. (2025), *Genetic basis of flavor complexity in sweet corn*](https://doi.org/10.1038/s41588-025-02401-0), *Nature Genetics* 57, 2842–2851.

| Data | Source and use |
|---|---|
| Kernel metabolites | Supplementary Table 12 of Li et al. provides the rank-inverse-normal values. Of 494 features, 473 passed the missing-value filter. |
| Genotypes and kernel expression | Kun Li (Crop Research Institute, Guangdong Academy of Agricultural Sciences, Guangzhou, China) supplied HapMap genotype calls for 295 lines and kernel transcript abundances (TPM) for 280 lines. Please request these processed matrices from the authors of the source study. Both matrices and the separately supplied pre-transformation metabolite values are excluded from the software and model records. |
| Raw reads | The [CNGB Sequence Archive](https://db.cngb.org/cnsa/) holds whole-genome sequencing reads for 295 accessions under **CNP0003213** and RNA-seq reads for 280 under **CNP0003294**. These accessions identify raw reads. Kun Li supplied the processed matrices used for validation. |

We matched 260 lines across genotypes and metabolites. Of these, 253 also had expression data. Sweet corn was used only for validation. The released files include analysis scripts and summary results. No sweet corn model is distributed.

## Training datasets

The study covers nine datasets from seven populations. The model archive covers CUBIC leaf and kernel, Rice210, HZAU leaf and grain, IPK and RIPR. WiDiv and AMP contributed to the analyses only.

| Dataset | Genotypes | Transcript abundance | Metabolites or composition traits |
|---|---|---|---|
| CUBIC leaf | [Liu et al. (2020)](https://doi.org/10.1186/s13059-020-1930-x) | [Jin et al. (2026)](https://doi.org/10.1038/s41588-026-02655-2) | Jin et al. (2026), Metabolomics Workbench ST003797 |
| CUBIC kernel | [Liu et al. (2020)](https://doi.org/10.1186/s13059-020-1930-x) | No expression input | [Jin et al. (2026)](https://doi.org/10.1038/s41588-026-02655-2), Metabolomics Workbench ST003797 |
| WiDiv | [Grzybowski et al. (2023)](https://doi.org/10.1111/tpj.16123) | [ENA PRJEB67964](https://www.ebi.ac.uk/ena/browser/view/PRJEB67964) | [Mathivanan et al. (2025)](https://doi.org/10.1186/s12864-025-11580-3) |
| AMP kernel | ZEAMAP, [Gui et al. (2020)](https://doi.org/10.1016/j.isci.2020.101241), `AMP_SNP_anno.vcf.gz` | [GEO GSE110315](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE110315), [Pang et al. (2019)](https://doi.org/10.1111/tpj.14193) | ZEAMAP phenotype tables, [Wen et al. (2014)](https://doi.org/10.1038/ncomms4438) and [Li et al. (2013)](https://doi.org/10.1038/ng.2484) |
| Rice210 | [Xie et al. (2010)](https://doi.org/10.1073/pnas.1005931107) | [Wang et al. (2014)](https://doi.org/10.1093/jxb/ert464), [GEO platform GPL2025](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL2025) | [Gong et al. (2013)](https://doi.org/10.1073/pnas.1319681110) |
| HZAU leaf | [RiceVarMap v2](https://ricevarmap.ncpgr.cn/v2/), [Zhao et al. (2021)](https://doi.org/10.1016/j.molp.2021.06.025) | No expression input | [Chen et al. (2014)](https://doi.org/10.1038/ng.3007) |
| HZAU grain | [RiceVarMap v2](https://ricevarmap.ncpgr.cn/v2/), [Zhao et al. (2021)](https://doi.org/10.1016/j.molp.2021.06.025) | No expression input | [Chen et al. (2016)](https://doi.org/10.1038/ncomms12767) |
| IPK | [Knoch et al. (2021)](https://doi.org/10.1007/s00122-020-03759-x), Data S1 | Knoch et al., Data S1 | Knoch et al., Data S1 |
| RIPR | [York Oilseed Rape Knowledgebase](https://yorknowledgebase.hosted.york.ac.uk/resources.html), `RIPR_snp.zip` | York Oilseed Rape Knowledgebase, `RIPR_gem_rpkm.zip` | Kittipol et al. (2019), [study](https://doi.org/10.1016/j.jplph.2019.06.001) and [dataset description](https://doi.org/10.1016/j.dib.2019.104402) |

**CUBIC.** The Genome Sequence Archive holds the raw [whole-genome reads (CRA000171)](https://ngdc.cncb.ac.cn/gsa/browse/CRA000171) and [leaf RNA-seq reads (CRA001241)](https://ngdc.cncb.ac.cn/gsa/browse/CRA001241). Metabolomics Workbench ST003797 identifies the raw GC–MS data. These accessions belong to the CUBIC training population. The sweet corn validation panel above is a separate population.

**Rice210.** We obtained all three matrices from the Rice 210 subset of *Data_TOP*, compiled by Wenyu Yang (2022) and deposited on [figshare, version 1](https://doi.org/10.6084/m9.figshare.19312205.v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We harmonised the matrices for model fitting. The 210 lines are recombinant inbreds from Zhenshan 97 × Minghui 63. Low-coverage resequencing yielded 1,619 parental bins (Xie et al., 2010). The flag-leaf transcriptome was assayed at heading in **2008** on the Affymetrix Rice Genome Array (GPL2025, 24,994 probe sets) using pooled RNA from two biological replicates. Widely targeted LC–MS measured 683 flag-leaf features on the same lines in **2009**. Metabolite values are means of two biological replicates. Please cite the data compilation and the original studies in the table.

**RIPR.** The 288 accessions in this analysis are a subset of the 383-accession panel described by [Havlíčková et al. (2018)](https://doi.org/10.1111/tpj.13767). [Harper et al. (2012)](https://doi.org/10.1038/nbt.2302) describes the associative transcriptomics method. The SNP and expression matrices came from the York database listed above. The 14 glucosinolates were measured in four-week-old leaves from plants grown separately from those used for RNA sequencing (Kittipol et al., 2019).

## Validation datasets

| Dataset | Source studies and access |
|---|---|
| Matsuda 2015 | [Matsuda et al. (2015)](https://doi.org/10.1111/tpj.12681) and [Yonemaru et al. (2012)](https://doi.org/10.1371/journal.pone.0032982) |
| Katz 2021 | [Katz et al. (2021)](https://doi.org/10.7554/eLife.67784), [1001 Genomes](https://doi.org/10.1016/j.cell.2016.05.063) and [Kawakatsu et al. (2016)](https://doi.org/10.1016/j.cell.2016.06.044), [GEO GSE80744](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE80744) |
| Goodman 282 leaf tip | [Zhou et al. (2019)](https://doi.org/10.1105/tpc.18.00772), [Kremling et al. (2018)](https://doi.org/10.1038/nature25966) and [Bukowski et al. (2018)](https://doi.org/10.1093/gigascience/gix134) |
| Goodman 282 leaf base | Zhou et al. (2019), Kremling et al. (2018) and Bukowski et al. (2018), as for the leaf tip |
| Goodman 282 kernel | [Hasan et al. (2026), preprint](https://doi.org/10.64898/2026.08.26.747334) and [Kremling et al. (2018)](https://doi.org/10.1038/nature25966) |
| Rice flag-leaf panel | [Obih et al. (2026), preprint](https://doi.org/10.64898/2026.09.28.754946) |
| Sweet corn kernel | [Li et al. (2025)](https://doi.org/10.1038/s41588-025-02401-0). Access to the processed matrices is described above. |

## Files and rights

The software record contains the CropMetaCast package, analysis scripts and selected derived results and test inputs. The PlantMPA record includes model cards, fitted parameters, shared training references, Supplementary Data 1 and an additional workbook. Prediction uses reference data derived from the training datasets. The maize reference files also include B73 transcript sequences, gene identifiers and coordinate conversion files.

The MIT licence applies to the project software. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) applies to the original contributions in the model and data record to the extent that the authors hold the rights. Third-party materials retain their original terms. Check the source records for conditions on use, attribution and redistribution.
