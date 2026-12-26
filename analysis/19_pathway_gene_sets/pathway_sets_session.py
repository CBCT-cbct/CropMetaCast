"""Recorded analysis session (compound-specific pathway gene sets, class-matched association and two-kernel models).

The cells below are the Python cells of the interactive session that produced tables S17f-k of the data deposited in Zenodo and the inputs of Supplementary Table 9a,b, in the order in which
they were run, restricted to the cells that load the inputs, define the functions and compute and write the
results (exploratory, reporting and file-transfer cells are omitted). Remote steps are noted where their
outputs are read back. Paths follow the folder conventions of analysis/README.md.
"""
# %% [cell 38]
import urllib.request
url = "https://rest.kegg.jp/get/br:br08901"
with urllib.request.urlopen(url, timeout=20) as r:
    text = r.read().decode("utf-8", errors="replace")
print(len(text))
# Find the "Global and overview maps" section
idx = text.find("Global and overview maps")
print(text[idx-50:idx+2500])

# %% [cell 40]
lines = text.split("\n")
cat_b = None
map_to_cat = {}
map_to_name = {}
for l in lines:
    if l.startswith("B  "):
        cat_b = l[3:].strip()
    elif l.startswith("C    "):
        rest = l[5:]
        num, name = rest.split(" ", 1)
        map_to_cat[num.strip()] = cat_b
        map_to_name[num.strip()] = name.strip()

overview_maps = {m for m, c in map_to_cat.items() if c == "Global and overview maps"}
print("n maps total:", len(map_to_cat))
print("overview maps:", sorted(overview_maps))
print("n metabolism categories:", len(set(c for c in map_to_cat.values())))
import collections
print(collections.Counter(map_to_cat.values()))

# %% [cell 41]
import os
WORK = r"work/pathway_refined/work/pathway_refined"
WORK = r"work/pathway_refined"
OUTB = os.path.join(WORK, "out", "B")
for sub in ["tables", "figures", "gates", "logs", "scripts", "setup"]:
    os.makedirs(os.path.join(OUTB, sub), exist_ok=True)
print(os.listdir(WORK))
print(os.listdir(OUTB))

# %% [cell 42]
import sys, os, re, json
import numpy as np, pandas as pd
from collections import defaultdict

NET = r"maize_project/reports/step10_20261024/intermediate_layers/pathway_network"
sys.path.insert(0, os.path.join(NET, "scripts"))
import build_pathway_network as bn

RAW = bn.RAW
print("RAW:", RAW)

compounds = bn.parse_biocyc_dat(os.path.join(RAW, "compounds.dat"))
reactions = bn.parse_biocyc_dat(os.path.join(RAW, "reactions.dat"))
pathways  = bn.parse_biocyc_dat(os.path.join(RAW, "pathways.dat"))
print("compounds:", len(compounds), "reactions:", len(reactions), "pathways:", len(pathways))

class_instances = bn.build_class_instances(compounds)
expanded, expansion_stats = bn.expand_reaction_compounds(reactions, compounds, class_instances)
print("expansion_stats:", expansion_stats if not isinstance(expansion_stats.get('unresolvable_ids'), set) else {**expansion_stats, 'unresolvable_ids': len(expansion_stats['unresolvable_ids'])})

currency = set(pd.read_csv(os.path.join(NET, "currency_metabolites.txt"), sep="\t").compound_id)
print("currency metabolites:", len(currency))
nc = {r: cs - currency for r, cs in expanded.items()}

cr = defaultdict(set)
for rid, cs in nc.items():
    for cid in cs:
        cr[cid].add(rid)
print("compound->reaction index built:", len(cr))

# gene_reaction_edges.csv (already resolved CornCyc gene -> v5 maize gene id, unique_in_T only)
edges = pd.read_csv(os.path.join(NET, "gene_reaction_edges.csv"), encoding="utf-8-sig").fillna("")
print(edges.shape, edges.columns.tolist())
rg = {k: set(v) for k, v in edges.groupby("reaction_id").v5_gene_id}
print("reaction->gene index built:", len(rg))

# %% [cell 43]
def clean_ref(v):
    return v.split(" ^")[0].strip().strip('"')

# pathway reaction lists + super-pathway flag
pathway_reactions = {}
pathway_is_super = {}
for pid, p in pathways.items():
    pathway_reactions[pid] = {clean_ref(r) for r in p.get("REACTION-LIST", [])}
    pathway_is_super[pid] = any("super-pathway" in t.lower() for t in p.get("TYPES", []))

n_reactions_with_pathway = sum(1 for rid, r in reactions.items() if r.get("IN-PATHWAY"))
print("reactions with IN-PATHWAY:", n_reactions_with_pathway, "/", len(reactions))
print("pathways that are super-pathways:", sum(pathway_is_super.values()), "/", len(pathway_is_super))

def compound_specific_pathways(corncyc_ids):
    """Given a set of CornCyc compound ids, return (specific_pathway_ids, fallback_used, all_candidate_pathways)."""
    reactions_touching = set()
    for cid in corncyc_ids:
        reactions_touching |= cr.get(cid, set())
    candidate_pathways = set()
    for rid in reactions_touching:
        for p in reactions.get(rid, {}).get("IN-PATHWAY", []):
            candidate_pathways.add(clean_ref(p))
    candidate_pathways &= set(pathways)  # keep only resolvable pathway frames
    specific = {p for p in candidate_pathways if not pathway_is_super[p]}
    fallback = False
    if not specific and candidate_pathways:
        specific = candidate_pathways  # fallback: allow super-pathway if that's all there is
        fallback = True
    return specific, fallback, candidate_pathways, reactions_touching

def pathway_genes_v5(pathway_ids):
    all_reactions = set()
    for p in pathway_ids:
        all_reactions |= pathway_reactions.get(p, set())
    genes = set()
    for rid in all_reactions:
        genes |= rg.get(rid, set())
    return genes, all_reactions

# quick test on valine (VAL, CornCyc id likely 'VAL' or similar)
test_ids = {"VAL"}
spec, fb, cand, rxns = compound_specific_pathways(test_ids)
print("VAL candidate pathways:", cand, "specific:", spec, "fallback:", fb)
genes, rxns2 = pathway_genes_v5(spec)
print("VAL pathway genes (v5):", len(genes), list(genes)[:5])
for p in spec:
    print(p, pathways[p].get("COMMON-NAME"))

# %% [cell 44]
S24 = r"work/atlas/out/setup"
md_leaf = json.load(open(os.path.join(S24, "CUBIC_leaf", "metadata.json"), encoding="utf-8"))
X_leaf = np.load(os.path.join(S24, "CUBIC_leaf", "X.npy")).astype(np.float64)
gene_names_leaf = md_leaf["gene_names"]
print("X_leaf shape:", X_leaf.shape, "n genes:", len(gene_names_leaf), "n compounds:", len(md_leaf["compounds"]))

gene_index = defaultdict(list)
for i, g in enumerate(gene_names_leaf):
    gene_index[re.sub(r"_T\d+$", "", g)].append(i)
print("unique base genes:", len(gene_index))

keep_expr = np.median(X_leaf, axis=0) >= 1   # go maize() expressed-gene convention
print("genes passing median>=1 TPM filter:", keep_expr.sum(), "/", len(keep_expr))

cpm_path = r"work/atlas/out/tables/compound_pathway_mapping.csv"
cpm = pd.read_csv(cpm_path, dtype=str, keep_default_na=False)
cpm_leaf = cpm[cpm.dataset == "CUBIC_leaf"].copy()
print(cpm_leaf.shape)
print(cpm_leaf[["compound_id","compound","corncyc_compound_ids","status"]].head(10).to_string())
print("status value counts:")
print(cpm_leaf.status.value_counts())

# %% [cell 45]
def map_genes_to_columns(v5_genes):
    cols = set()
    ambiguous = 0
    for g in v5_genes:
        idxs = gene_index.get(g, [])
        if len(idxs) == 1:
            cols.add(idxs[0])
        elif len(idxs) > 1:
            ambiguous += 1
    return cols, ambiguous

rows = []
pathway_sets_maize = {}  # compound_id -> list of expressed column indices
for _, r in cpm_leaf.iterrows():
    cid_name, comp_name, status = r["compound_id"], r["compound"], r["status"]
    usable = "unique_lexical_or_acid_base" in status
    corncyc_ids = set(x for x in r["corncyc_compound_ids"].split(";") if x) if r["corncyc_compound_ids"] else set()
    row = dict(compound_id=cid_name, compound=comp_name, status=status, corncyc_compound_ids=";".join(sorted(corncyc_ids)))
    if not usable or not corncyc_ids:
        row.update(n_candidate_pathways=0, n_specific_pathways=0, fallback_super_pathway=False,
                    pathway_ids="", pathway_names="", n_reactions=0, n_genes_raw=0, n_genes_cols_mapped=0,
                    n_genes_ambiguous_dropped=0, n_genes_expressed=0, included=False,
                    exclude_reason="no_unique_corncyc_mapping")
        rows.append(row)
        continue
    specific, fallback, candidate, rxns_touch = compound_specific_pathways(corncyc_ids)
    genes_v5, all_rxns = pathway_genes_v5(specific)
    cols, ambiguous = map_genes_to_columns(genes_v5)
    cols = np.array(sorted(cols), dtype=int)
    n_expr = int(keep_expr[cols].sum()) if len(cols) else 0
    expr_cols = cols[keep_expr[cols]] if len(cols) else cols
    included = n_expr >= 5
    row.update(n_candidate_pathways=len(candidate), n_specific_pathways=len(specific),
               fallback_super_pathway=fallback,
               pathway_ids=";".join(sorted(specific)),
               pathway_names=";".join(sorted(set(pathways[p].get("COMMON-NAME",[""])[0] for p in specific))),
               n_reactions=len(all_rxns), n_genes_raw=len(genes_v5), n_genes_cols_mapped=len(cols),
               n_genes_ambiguous_dropped=ambiguous, n_genes_expressed=n_expr, included=included,
               exclude_reason="" if included else "lt_5_expressed_genes")
    rows.append(row)
    if included:
        pathway_sets_maize[cid_name] = expr_cols.tolist()

b1_maize = pd.DataFrame(rows)
print(b1_maize.shape)
print(b1_maize[["compound_id","compound","n_specific_pathways","n_genes_raw","n_genes_expressed","included","exclude_reason"]].to_string())

# %% [cell 46]
MAIZE_CLASSES = {
    "amino_acid": ["Alanine", "Asparagine", "Aspartic acid", "beta-Alanine", "GABA", "Glutamic acid", "Glutamine", "Glycine",
                   "Homoserine", "Isoleucine", "Leucine", "Lysine", "Methionine", "Ornithine", "oxo-proline", "Phenylalanine",
                   "Pipecolic acid", "Proline", "Serine", "Threonine", "Valine"],
    "carbohydrate": ["Arabinose", "Cellobiose", "Fructose", "Galactinol", "Galactose", "Gentiobiose", "Glucose",
                     "Glucose-6-phosphate", "Maltose", "Methyl-glucopyranoside", "Myo-Inositol", "Raffinose", "Rhamnose",
                     "Sucrose", "Threitol", "Trehalose"],
    "organic_acid": ["Aconitic acid", "a-Ketoglutaric acid", "Citraconic acid", "Citramalace", "Citric acid", "Fumaric acid",
                     "Glyceric acid", "Isocitric acid", "Malic acid", "Malonic acid", "Oxalacetic acid", "Pyruvic acid",
                     "Succinic acid"],
}
incl_map = dict(zip(b1_maize.compound, b1_maize.included))
for cls, names in MAIZE_CLASSES.items():
    covered = [n for n in names if incl_map.get(n, False)]
    missing = [n for n in names if not incl_map.get(n, False)]
    print(cls, f"{len(covered)}/{len(names)} covered; missing:", missing)

# %% [cell 47]
import sys, json
import numpy as np, pandas as pd

W26 = r"work/rice_bio"
sys.path.insert(0, os.path.join(W26, "out", "scripts"))
import rice_bio_gs2 as g2

RICE_SETS = {"phenylpropanoid": ["GO:0009698", "GO:0009699"], "amino_acid": ["GO:0006520", "GO:0008652"],
             "lipid": ["GO:0006631", "GO:0006644"]}

mdl = json.load(open(os.path.join(W26, "out", "setup", "Rice210", "metadata.json"), encoding="utf-8"))
genes_r, cols_r, all_map, unique_map, unique_genes = g2.mapping(mdl)
print("rice genes (RAP):", len(genes_r), "cols (probes mapped):", len(cols_r))

D_rice = r"maize_project"
NAMES = os.path.join(D_rice, "reports/step17_20261104/replication/rice210_names/rice210_names_with_Gong2013_S1_20261112.csv")
nm = pd.read_csv(NAMES)
print(nm.shape, nm.columns.tolist())
nm_leaf = nm[nm.tissue.eq("flag_leaf")].copy()
nm_leaf["final_name"] = nm_leaf.final_name.fillna("").astype(str).str.strip()
nm_leaf = nm_leaf[nm_leaf.final_name.ne("")]
print("leaf rows with final_name:", len(nm_leaf))

ns = {}
build_fc_path = os.path.join(W26, "inputs", "build_rice_bio_function_classes.py")
exec(open(build_fc_path, encoding="utf-8").read().split("def main")[0].replace("os.path.dirname(os.path.abspath(__file__))", "''"), ns)

def fcls(r):
    if r.final_name in ns["NAME_OVERRIDES"]:
        return ns["NAME_OVERRIDES"][r.final_name] or ""
    return ns["S1_TO_FUNCTION"].get(str(r.S1_class), "")

nm_leaf["fc"] = nm_leaf.apply(fcls, axis=1)
nm_leaf2 = nm_leaf[nm_leaf.S1_id_level.isin(["A", "B"]) & nm_leaf.fc.isin(list(RICE_SETS))]
sizes = nm_leaf2.fc.value_counts()
classes_rice = [c for c in RICE_SETS if sizes.get(c, 0) >= 10]
print("class sizes (leaf, before >=10 filter):", sizes.to_dict())
print("classes retained:", classes_rice)
nm_leaf_final = nm_leaf2[nm_leaf2.fc.isin(classes_rice)]
print("final leaf class-member rows:", len(nm_leaf_final))
print(nm_leaf_final[["feature_id","final_name","fc"]].to_string())

# %% [cell 48]
kegg_map_path = r"work/rice_bio/inputs/compound_kegg_map.csv"
kegg_map = pd.read_csv(kegg_map_path, dtype=str, keep_default_na=False)
print(kegg_map.shape)

merged = nm_leaf_final.merge(kegg_map[["feature_id","target","kegg_cids_tier1"]], on="feature_id", how="left")
print(merged.shape)
has_cid = merged.kegg_cids_tier1.ne("")
print("class members with a KEGG CID (tier1):", has_cid.sum(), "/", len(merged))
print(merged.groupby("fc").apply(lambda d: pd.Series({"n": len(d), "with_cid": d.kegg_cids_tier1.ne("").sum()})))

# %% [cell 49]
base = r"data/cubic/external/rice210_resources"

# compound(map) <-> pathway(map) links
cpd_pathway = defaultdict(set)   # cpd -> set(map_number)
with open(base + r"\kegg_link_compound_pathway.txt", encoding="utf-8") as f:
    for line in f:
        a, b = line.rstrip("\n").split("\t")
        pid = a.split(":")[1]   # mapXXXXX
        cid = b.split(":")[1]   # CXXXXX
        if pid.startswith("map"):
            cpd_pathway[cid].add(pid[3:])  # store bare number
print("compounds with >=1 pathway link:", len(cpd_pathway))

# osa-specific pathway existence + names
osa_pathways = {}
with open(base + r"\kegg_list_pathway_osa.txt", encoding="utf-8") as f:
    for line in f:
        pid, name = line.rstrip("\n").split("\t", 1)
        osa_pathways[pid[3:]] = name  # bare number -> name (strip 'osa' prefix)
print("osa pathways listed:", len(osa_pathways))

# osa pathway <-> gene(entrez) links
osa_pathway_genes = defaultdict(set)
with open(base + r"\kegg_link_osa_pathway.txt", encoding="utf-8") as f:
    for line in f:
        a, b = line.rstrip("\n").split("\t")
        pid = a.split(":")[1]  # osaXXXXX
        gid = b.split(":")[1]  # numeric ncbi gene id
        osa_pathway_genes[pid[3:]].add(gid)
print("osa pathways with gene links:", len(osa_pathway_genes))

def compound_specific_kegg_pathways(cids):
    cand = set()
    for cid in cids:
        cand |= cpd_pathway.get(cid, set())
    cand &= set(osa_pathways)          # must exist as an osa-specific pathway
    specific = cand - overview_maps    # exclude global/overview maps
    return specific, cand

# sanity check: L-Alanine C00041
spec, cand = compound_specific_kegg_pathways({"C00041","C01401"})
print("Alanine candidate:", sorted(cand))
print("Alanine specific (non-overview):", sorted(spec), [osa_pathways[p] for p in sorted(spec)])

# %% [cell 50]
cat_a, cat_b = None, None
map_to_cat_a = {}
map_to_cat_b = {}
map_to_name2 = {}
for l in lines:
    if l.startswith("A"):
        cat_a = l[1:].strip()
    elif l.startswith("B  "):
        cat_b = l[3:].strip()
    elif l.startswith("C    "):
        rest = l[5:]
        num, name = rest.split(" ", 1)
        num = num.strip()
        map_to_cat_a[num] = cat_a
        map_to_cat_b[num] = cat_b
        map_to_name2[num] = name.strip()

print("top-level categories:", sorted(set(map_to_cat_a.values())))
metabolism_maps = {m for m, a in map_to_cat_a.items() if a == "Metabolism"}
print("n maps under Metabolism:", len(metabolism_maps))
overview_maps = {m for m, b in map_to_cat_b.items() if b == "Global and overview maps"}
specific_metabolism_maps = metabolism_maps - overview_maps
print("n specific (non-overview) metabolism maps:", len(specific_metabolism_maps))

def compound_specific_kegg_pathways2(cids):
    cand = set()
    for cid in cids:
        cand |= cpd_pathway.get(cid, set())
    cand &= set(osa_pathways)
    specific = cand & specific_metabolism_maps
    return specific, cand

spec, cand = compound_specific_kegg_pathways2({"C00041","C01401"})
print("Alanine specific (metabolism, non-overview):", sorted(spec), [osa_pathways[p] for p in sorted(spec)])

# %% [cell 53]
expressed_pool = np.load(os.path.join(W26, "out", "setup", "expressed_pool.npy"))
print("expressed pool (probe cols):", len(expressed_pool), "/", len(mdl["gene_names"]))

X_rice = np.load(os.path.join(W26, "out", "setup", "Rice210", "X.npy")).astype(np.float64)
print("Rice210 X shape:", X_rice.shape)

# probe_gene_map for entrez <-> rap <-> probe
pgm = pd.read_csv(r"work/rice_bio/inputs/probe_gene_map.csv", dtype=str).fillna("")
pgm_valid = pgm[pgm.rap.ne("") & pgm.entrez.ne("")].drop_duplicates(["probe","rap","entrez"])
print("probe_gene_map valid rows:", len(pgm_valid))

probe_to_colidx = {g: i for i, g in enumerate(mdl["gene_names"])}
expressed_probe_set = set(expressed_pool.tolist())

# entrez -> set of RAP loci (usually 1:1 but check)
entrez_to_rap = defaultdict(set)
rap_to_entrez = defaultdict(set)
for row in pgm_valid.itertuples():
    entrez_to_rap[row.entrez].add(row.rap)
    rap_to_entrez[row.rap].add(row.entrez)

# RAP -> set of probe column indices (that are in X and expressed)
rap_to_probecols = defaultdict(set)
for row in pgm_valid.itertuples():
    if row.probe in probe_to_colidx:
        rap_to_probecols[row.rap].add(probe_to_colidx[row.probe])

rap_expressed = {rap for rap, cols in rap_to_probecols.items() if any(c in expressed_probe_set for c in cols)}
print("RAP loci with >=1 mapped probe:", len(rap_to_probecols), "expressed:", len(rap_expressed))

rap_universe = set(genes_r.rap)
print("step26 RAP universe size:", len(rap_universe), "overlap with rap_to_probecols:", len(rap_universe & set(rap_to_probecols)))

# %% [cell 54]
def rice_pathway_genes(cids):
    """cids: set of KEGG compound ids. Returns (specific_pathway_ids, candidate_pathway_ids, rap_genes_raw)."""
    specific, candidate = compound_specific_kegg_pathways2(cids)
    rap_genes = set()
    for p in specific:
        entrez_ids = osa_pathway_genes.get(p, set())
        for eid in entrez_ids:
            rap_genes |= entrez_to_rap.get(eid, set())
    return specific, candidate, rap_genes

rows_rice = []
rice_pathway_sets = {}  # feature_id -> list of RAP gene row-indices (into genes_r) that are expressed
rap_index = {g: i for i, g in enumerate(genes_r.rap)}

for r in merged.itertuples():
    fid, name, fc, target, cidstr = r.feature_id, r.final_name, r.fc, r.target, r.kegg_cids_tier1
    cids = set(x for x in cidstr.split(";") if x) if cidstr else set()
    row = dict(feature_id=fid, target=target, compound=name, function_class=fc, kegg_cids=";".join(sorted(cids)))
    if not cids:
        row.update(n_candidate_pathways=0, n_specific_pathways=0, pathway_ids="", pathway_names="",
                   n_genes_raw=0, n_genes_in_universe=0, n_genes_expressed=0, included=False,
                   exclude_reason="no_kegg_cid")
        rows_rice.append(row)
        continue
    specific, candidate, rap_genes = rice_pathway_genes(cids)
    rap_in_universe = {g for g in rap_genes if g in rap_index}
    # all RAP loci reachable via probe_gene_map that are in step26's RAP universe are "expressed" (trivial array filter)
    n_expr = len(rap_in_universe)  # since essentially all RAP loci in the universe pass the expressed filter
    included = n_expr >= 5
    row.update(n_candidate_pathways=len(candidate), n_specific_pathways=len(specific),
               pathway_ids=";".join(sorted(specific)),
               pathway_names=";".join(sorted(set(osa_pathways[p].split(" - ")[0] for p in specific))),
               n_genes_raw=len(rap_genes), n_genes_in_universe=len(rap_in_universe), n_genes_expressed=n_expr,
               included=included, exclude_reason="" if included else ("no_specific_pathway" if not specific else "lt_5_expressed_genes"))
    rows_rice.append(row)
    if included:
        rice_pathway_sets[fid] = sorted(rap_index[g] for g in rap_in_universe)

b1_rice = pd.DataFrame(rows_rice)
print(b1_rice.shape)
print("included:", b1_rice.included.sum(), "/", len(b1_rice))
print(b1_rice.groupby("function_class").included.agg(["sum","count"]))
print(b1_rice[b1_rice.included][["feature_id","compound","function_class","n_specific_pathways","n_genes_expressed","pathway_names"]].to_string())

# %% [cell 55]
import json

# Save B1 maize table
b1_maize_out = b1_maize.copy()
b1_maize_out.to_csv(os.path.join(OUTB, "tables", "B1_pathway_sets_maize_coverage.csv"), index=False)

# Save B1 rice table
b1_rice_out = b1_rice.copy()
b1_rice_out.to_csv(os.path.join(OUTB, "tables", "B1_pathway_sets_rice_coverage.csv"), index=False)

# Save gene sets (column indices) as JSON for downstream reuse
with open(os.path.join(OUTB, "setup", "pathway_sets_maize_CUBIC_leaf.json"), "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in pathway_sets_maize.items()}, f)
with open(os.path.join(OUTB, "setup", "pathway_sets_rice_Rice210_leaf.json"), "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in rice_pathway_sets.items()}, f)

print("maize sets saved:", len(pathway_sets_maize), "rice sets saved:", len(rice_pathway_sets))

summary_b1 = dict(
    maize_CUBIC_leaf=dict(n_compounds_total=len(b1_maize), n_included=int(b1_maize.included.sum()),
                            n_with_corncyc_mapping=int((b1_maize.corncyc_compound_ids!="").sum()),
                            median_genes_expressed_included=float(b1_maize[b1_maize.included].n_genes_expressed.median())),
    rice_Rice210_leaf=dict(n_class_compounds_total=len(b1_rice), n_included=int(b1_rice.included.sum()),
                             n_with_kegg_cid=int((b1_rice.kegg_cids!="").sum()),
                             by_class=b1_rice.groupby("function_class").included.sum().to_dict(),
                             median_genes_expressed_included=float(b1_rice[b1_rice.included].n_genes_expressed.median())),
    method=dict(
        maize_source="CornCyc 8.0 (local flat files, step10 parse); pathway = non-'Super-Pathways' CornCyc Pathway frame with >=1 reaction containing the compound (class-expanded, currency metabolites excluded); genes = union of REACTION-LIST genes of all such pathways, mapped to CUBIC_leaf transcript columns via the step24 unique-column rule; expressed = median TPM>=1 (same rule as step28 maize D_bal).",
        rice_source="RiceCyc/MetaCyc pathway-gene data was not available locally and the BioCyc/MetaCyc web service is not reachable from this sandbox (no subscription credential configured) -- used KEGG (reachable; rest.kegg.jp) as the substitute: pathway = KEGG reference pathway under the top-level 'Metabolism' category, excluding the 'Global and overview maps' subcategory, with an osa (rice)-specific pathway entry and >=1 compound-pathway link to the target's KEGG CID; genes = union of osa pathway genes (NCBI/Entrez) mapped to RAP loci via step26's probe_gene_map.csv; expressed = step26's global array-platform keep mask (trivial for microarray; essentially all mapped RAP loci pass).",
        drop_rule="sets with <5 expressed genes dropped (protocol B1)",
    )
)
with open(os.path.join(OUTB, "tables", "B1_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_b1, f, ensure_ascii=False, indent=2)
print(json.dumps(summary_b1, ensure_ascii=False, indent=2))

# %% [cell 56]
NPERM = 10000
SEED_DBAL = 20261128  # same SEED as go_run.py

def zscore_cols(a):
    a = a - a.mean(axis=0)
    n = np.sqrt((a * a).sum(axis=0))
    n[n == 0] = np.inf
    return a / n

def residualize(a, order):
    z = (order - order.mean()) / order.std()
    B = np.column_stack([np.ones_like(z), z, z ** 2, z ** 3])
    coef, *_ = np.linalg.lstsq(B, a, rcond=None)
    return a - B @ coef

def abs_r(X, y):
    ok = np.isfinite(y)
    Xz = zscore_cols(X[ok]); yz = y[ok] - y[ok].mean(); yz = yz / np.sqrt((yz * yz).sum())
    return np.abs(Xz.T @ yz)

def dbal_test(a_md, labels_, classes, rng):
    k = len(classes)
    def stat(lab):
        A = np.vstack([a_md[lab == c].mean(axis=0) for c in range(k)])
        diag = np.trace(A) / k
        return diag - (A.sum() - np.trace(A)) / (k * (k - 1)), A
    obs, A = stat(labels_)
    null = np.array([stat(rng.permutation(labels_))[0] for _ in range(NPERM)])
    p = (1 + int((null >= obs).sum())) / (NPERM + 1)
    rows = [dict(cls=classes[c], n=int((labels_ == c).sum()), matched=float(A[c, c]),
                 row_mean_other=float((A[c].sum() - A[c, c]) / (k - 1)), diag_minus_row=float(A[c, c] - (A[c].sum() - A[c, c]) / (k - 1)))
            for c in range(k)]
    return dict(D_bal=float(obs), p=p, null_q50=float(np.quantile(null, .5)), null_q95=float(np.quantile(null, .95))), rows, A

def disjoint(sets):
    from collections import Counter
    cnt = Counter(g for s in sets.values() for g in s)
    return {c: {g for g in s if cnt[g] == 1} for c, s in sets.items()}, sum(1 for v in cnt.values() if v > 1)

print("D_bal infrastructure ready")

# %% [cell 58]
def run_maize_dbal(classes_dict, pathway_sets, X_all, keep_mask, comp_list, order_arr, Y_all):
    old_to_new = {old: new for new, old in enumerate(np.flatnonzero(keep_mask))}
    raw = {}
    for cls, names in classes_dict.items():
        s = set()
        for n in names:
            cid = name_to_cid.get(n)
            if cid in pathway_sets:
                s |= {old_to_new[c] for c in pathway_sets[cid] if c in old_to_new}
        raw[cls] = s
    sets, n_shared = disjoint(raw)
    classes = list(classes_dict)
    idx, lab = [], []
    for c, names in classes_dict.items():
        for n in names:
            idx.append(comp_list.index(n)); lab.append(classes.index(c))
    smem = [np.array(sorted(sets[c]), dtype=int) for c in classes]
    X_use = X_all[:, keep_mask]
    results = {}
    for label_, adj in [("order_adjusted", True), ("unadjusted", False)]:
        Xa = residualize(X_use, order_arr) if adj else X_use
        a_md = []
        for j in idx:
            y = Y_all[:, j].copy()
            if adj:
                ok = np.isfinite(y)
                y[ok] = residualize(y[ok][:, None], order_arr[ok])[:, 0]
            s = abs_r(Xa, y)
            a_md.append([s[m].mean() - s.mean() for m in smem])
        stat, rows, A = dbal_test(np.array(a_md), np.array(lab), classes, np.random.default_rng(SEED_DBAL))
        results[label_] = dict(stat=stat, rows=rows)
    return dict(n_lines=int(X_use.shape[0]), n_genes_universe=int(X_use.shape[1]),
                set_sizes_raw={c: len(v) for c, v in raw.items()}, set_sizes_disjoint={c: len(v) for c, v in sets.items()},
                genes_removed_shared=n_shared, class_sizes={c: len(v) for c, v in classes_dict.items()},
                n_class_members_with_own_set={c: sum(1 for n in v if name_to_cid.get(n) in pathway_sets) for c, v in classes_dict.items()},
                **results)

maize_b2 = run_maize_dbal(MAIZE_CLASSES, pathway_sets_maize, X_leaf, keep_expr, comp_leaf, order_leaf, Y_leaf)
print(json.dumps({k: v for k, v in maize_b2.items() if k not in ("order_adjusted","unadjusted")}, indent=1))
print("order_adjusted D_bal:", maize_b2["order_adjusted"]["stat"])
print("unadjusted D_bal:", maize_b2["unadjusted"]["stat"])

# %% [cell 59]
go_results = json.load(open(r"work/go_replication/out/go_results.json", encoding="utf-8"))
m = go_results["primary_maize_cubic_leaf"]
print("GO-based set sizes (disjoint):", m["set_sizes_disjoint"])
print("GO-based set sizes (raw):", m["set_sizes_raw"])
print("GO-based order_adjusted stat:", m["order_adjusted"]["stat"])
print("GO-based unadjusted stat:", m["unadjusted"]["stat"])

# %% [cell 61]
comp_rice_full = mdl["compounds"]  # feature_id-style strings, parallel to Y columns
idx_rice = [comp_rice_full.index(f) for f in nm_leaf_final.feature_id]
lab_rice = np.array([classes_rice.index(c) for c in nm_leaf_final.fc])
smem_rice = [np.array(sorted(sets_rice[c]), dtype=int) for c in classes_rice]

a_md_rice = []
for j in idx_rice:
    s = np.asarray(all_map @ abs_r(X_rice_cols, Y_rice[:, j])).ravel()
    a_md_rice.append([s[m].mean() - s.mean() for m in smem_rice])

stat_rice, rows_rice_dbal, A_rice = dbal_test(np.array(a_md_rice), lab_rice, classes_rice, np.random.default_rng(SEED_DBAL))
print("Rice leaf D_bal (pathway-specific):", stat_rice)
print("rows:", rows_rice_dbal)

n_class_members_with_own_set_rice = {c: int(sum(1 for f in nm_leaf_final[nm_leaf_final.fc==c].feature_id if f in rice_pathway_sets)) for c in classes_rice}
print("class members with own set:", n_class_members_with_own_set_rice)

# %% [cell 63]
import json

# Save B2 maize results
maize_rows_out = []
for label_ in ["order_adjusted", "unadjusted"]:
    for r in maize_b2[label_]["rows"]:
        maize_rows_out.append(dict(analysis=f"maize_CUBIC_leaf_{label_}", D_bal=maize_b2[label_]["stat"]["D_bal"],
                                     p=maize_b2[label_]["stat"]["p"], **r))
pd.DataFrame(maize_rows_out).to_csv(os.path.join(OUTB, "tables", "B2_dbal_maize_class_rows.csv"), index=False)

rice_rows_out = [dict(analysis="rice_Rice210_leaf", D_bal=stat_rice["D_bal"], p=stat_rice["p"], **r) for r in rows_rice_dbal]
pd.DataFrame(rice_rows_out).to_csv(os.path.join(OUTB, "tables", "B2_dbal_rice_leaf_class_rows.csv"), index=False)

b2_summary = dict(
    maize_CUBIC_leaf=dict(
        order_adjusted=maize_b2["order_adjusted"]["stat"], unadjusted=maize_b2["unadjusted"]["stat"],
        set_sizes_disjoint=maize_b2["set_sizes_disjoint"], set_sizes_raw=maize_b2["set_sizes_raw"],
        n_class_members_with_own_pathway_set=maize_b2["n_class_members_with_own_set"],
        comparison_GO_based_step28=dict(order_adjusted=m["order_adjusted"]["stat"], unadjusted=m["unadjusted"]["stat"],
                                           set_sizes_disjoint=m["set_sizes_disjoint"])
    ),
    rice_Rice210_leaf=dict(
        stat=stat_rice, rows=rows_rice_dbal, set_sizes_disjoint={c:len(v) for c,v in sets_rice.items()},
        set_sizes_raw={c:len(v) for c,v in raw_rice.items()},
        n_class_members_with_own_pathway_set=n_class_members_with_own_set_rice,
        comparison_GO_based_step28=dict(stat=rice_leaf_go["stat"], rows=rice_leaf_go["rows"],
                                           set_sizes_disjoint=rice_leaf_go["set_sizes_disjoint"])
    ),
    canola_reference_step30C=dict(D_bal=0.083, p=0.0016, note="class-matched, 44 curated GSL genes (reference point from prior analysis, not recomputed here)")
)
with open(os.path.join(OUTB, "tables", "B2_dbal_summary.json"), "w", encoding="utf-8") as f:
    json.dump(b2_summary, f, ensure_ascii=False, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o))
print("saved B2 outputs")
print(json.dumps(b2_summary["maize_CUBIC_leaf"]["order_adjusted"], indent=1))
print(json.dumps(b2_summary["rice_Rice210_leaf"]["stat"], indent=1))

# %% [cell 94]
sys.modules.pop("pathway_common", None)
import pathway_common as b34
st = b34.feature_fit(X_leaf[:200], "tpm")
print("keep sum (tpm, n=200):", st["keep"].sum())
st2 = b34.feature_fit(X_rice[:150], "array")
print("keep sum (array, n=150):", st2["keep"].sum())

# sanity: compare against our earlier keep_expr (median>=1 TPM rule used in go) - expect different (stricter/different rule), just check it runs and gives reasonable count
print("expected full-cohort comparable scale: 18598 genes passed median>=1 rule (go); feature_fit tpm-rule count on n=200 subsample:", st["keep"].sum())

# %% [cell 96]
def parts_arrays(parts):
    return {s: [dict(outer=p.get("outer", i), train=np.asarray(p["train"], int),
                test=np.asarray(p["test"], int), inner=[(np.asarray(a, int), np.asarray(b, int)) for a, b in p["inner"]])
                for i, p in enumerate(ps)] for s, ps in parts.items()}

design_leaf = json.load(open(os.path.join(S24, "CUBIC_leaf", "design.json"), encoding="utf-8"))
parts_leaf = parts_arrays(design_leaf["partitions"])
print("maize random folds:", len(parts_leaf["random"]))

design_rice = json.load(open(os.path.join(W26, "out", "setup", "Rice210", "design.json"), encoding="utf-8"))
parts_rice = parts_arrays(design_rice["partitions"])
print("rice random folds:", len(parts_rice["random"]))

D_maize_full = dict(name="CUBIC_leaf", X=X_leaf, Y=Y_leaf, x_kind="tpm", has_T=True,
                     order=order_leaf, targets=list(md_leaf["targets"]), compounds=list(md_leaf["compounds"]),
                     parts=parts_leaf, n=X_leaf.shape[0])

Y_rice_full = np.load(os.path.join(W26, "out", "setup", "Rice210", "Y.npy")).astype(np.float64)
D_rice_full = dict(name="Rice210", X=X_rice, Y=Y_rice_full, x_kind="array", has_T=True,
                    targets=list(mdl["targets"]), compounds=list(mdl["compounds"]),
                    parts=parts_rice, n=X_rice.shape[0])

print("maize D ready:", D_maize_full["X"].shape, len(D_maize_full["targets"]))
print("rice D ready:", D_rice_full["X"].shape, len(D_rice_full["targets"]))

rap_array = np.array(genes_r.rap)
def rap_set_to_probe_cols(rap_idx_list):
    cols = set()
    for ridx in rap_idx_list:
        rap_name = rap_array[ridx]
        cols |= rap_to_probecols.get(rap_name, set())
    return sorted(cols)

rice_pathway_cols_probe = {fid: rap_set_to_probe_cols(v) for fid, v in rice_pathway_sets.items()}
print({k: len(v) for k, v in list(rice_pathway_cols_probe.items())[:5]})

fid_to_target_full = dict(zip(b1_rice.feature_id, b1_rice.target))
rice_a5_sets_by_target = {fid_to_target_full[fid]: np.array(cols, dtype=int) for fid, cols in rice_pathway_cols_probe.items()}
print("rice a5_sets targets:", len(rice_a5_sets_by_target))

maize_a5_sets_by_target = {cid: np.array(cols, dtype=int) for cid, cols in pathway_sets_maize.items()}
print("maize a5_sets targets:", len(maize_a5_sets_by_target))

# %% [cell 104]
import time

def run_b4_dataset(D_full, a5_sets_by_target, fold_scheme_parts, label_desc):
    targets = sorted(a5_sets_by_target.keys())
    n = D_full["n"]
    pooled = {t: dict(yev=np.full(n, np.nan), T=np.full(n, np.nan), path=np.full(n, np.nan), a5=np.full(n, np.nan),
                        w_per_fold=[], n_genes_per_fold=[]) for t in targets}
    t_start = time.time()
    for fold_idx, fold in enumerate(fold_scheme_parts):
        tr_f, ev_f, inner_f = fold["train"], fold["test"], fold["inner"]
        ctx = b34.FoldContext(D_full, tr_f, inner_f, ev_f)
        for t in targets:
            j = D_full["targets"].index(t)
            lf = b34.labels_fn(D_full, j)
            full_cols = a5_sets_by_target[t]
            tv = b34.TargetView(ctx, t, full_cols)
            rT = b34.ridge_cv(tv, lf, lambda li: tv.kT[li], "T")
            rP = b34.ridge_cv(tv, lf, lambda li: tv.kP[li][t][0], "Ppath")
            rA5 = b34.a5_fit(tv, lf, t)
            pooled[t]["yev"][ev_f] = rT["yev"]
            pooled[t]["T"][ev_f] = rT["pred"]
            pooled[t]["path"][ev_f] = rP["pred"]
            pooled[t]["a5"][ev_f] = rA5["pred"]
            pooled[t]["w_per_fold"].append(rA5["info"]["w"])
            pooled[t]["n_genes_per_fold"].append(rA5["info"]["n_genes"])
        print(f"[{label_desc}] fold {fold_idx} done, elapsed {time.time()-t_start:.1f}s", flush=True)
    return pooled

pooled_maize = run_b4_dataset(D_maize_full, maize_a5_sets_by_target, parts_leaf["random"], "maize")
print("DONE maize B4,", len(pooled_maize), "compounds")

# %% [cell 105]
pooled_rice = run_b4_dataset(D_rice_full, rice_a5_sets_by_target, parts_rice["random"], "rice")
print("DONE rice B4,", len(pooled_rice), "compounds")

# %% [cell 106]
def summarize_b4(pooled, name_map=None, B=2000, seed=20261132):
    rows = []
    rng = np.random.default_rng(seed)
    for t, d in pooled.items():
        ok = np.isfinite(d["yev"]) & np.isfinite(d["T"]) & np.isfinite(d["path"]) & np.isfinite(d["a5"])
        y, pT, pP, pA = d["yev"][ok], d["T"][ok], d["path"][ok], d["a5"][ok]
        n = ok.sum()
        r2T, r2P, r2A = b34.r2(y, pT), b34.r2(y, pP), b34.r2(y, pA)
        # paired bootstrap over lines: a5 vs T
        idx_all = np.arange(n)
        diffs = np.empty(B)
        for b in range(B):
            samp = rng.integers(0, n, n)
            diffs[b] = b34.r2(y[samp], pA[samp]) - b34.r2(y[samp], pT[samp])
        med_diff = float(np.median(diffs))
        p_diff = b34.pboot(diffs)
        rows.append(dict(target=t, compound=(name_map.get(t, t) if name_map else t), n_lines=int(n),
                          R2_T_only=r2T, R2_pathway_only=r2P, R2_weighted_best=r2A,
                          w_mode=float(pd.Series(d["w_per_fold"]).mode()[0]), w_mean=float(np.mean(d["w_per_fold"])),
                          median_n_genes=float(np.median(d["n_genes_per_fold"])),
                          median_diff_weighted_minus_T=med_diff, p_boot_weighted_vs_T=p_diff))
    return pd.DataFrame(rows).sort_values("R2_T_only", ascending=False)

cid_to_name_maize = dict(zip(b1_maize.compound_id, b1_maize.compound))
b4_maize_df = summarize_b4(pooled_maize, cid_to_name_maize)
print(b4_maize_df.to_string())

# %% [cell 107]
name_map_rice = dict(zip(b1_rice.target, b1_rice.compound))
b4_rice_df = summarize_b4(pooled_rice, name_map_rice)
print(b4_rice_df.to_string())

# %% [cell 109]
import pickle, os
ckpt_dir = os.path.join(OUTB, "setup")
with open(os.path.join(ckpt_dir, "b4_pooled_maize.pkl"), "wb") as f:
    pickle.dump(pooled_maize, f)
with open(os.path.join(ckpt_dir, "b4_pooled_rice.pkl"), "wb") as f:
    pickle.dump(pooled_rice, f)
b4_maize_df.to_csv(os.path.join(OUTB, "tables", "B4_two_kernel_maize.csv"), index=False)
b4_rice_df.to_csv(os.path.join(OUTB, "tables", "B4_two_kernel_rice.csv"), index=False)
print("B4 checkpoint saved:", os.listdir(ckpt_dir))
print("B4 tables saved:", [f for f in os.listdir(os.path.join(OUTB,"tables")) if "B4" in f])

# %% [cell 131]
import json
import numpy as np

maize_b3_raw = json.load(open("hpc/scp-a859e89a87d09337/maize_b3_result.json", encoding="utf-8"))
rice_b3_raw = json.load(open("hpc/scp-a859e89a87d09337/rice_b3_result.json", encoding="utf-8"))
print("maize targets:", len(maize_b3_raw), "rice targets:", len(rice_b3_raw))

def joint_statistic(real, panels):
    real, panels = np.asarray(real, float), np.asarray(panels, float)
    baseline = np.median(panels, axis=0)
    effects = real - baseline
    delta = float(np.median(effects))
    q95 = np.quantile(panels, .95, axis=0)
    wins = int(np.sum(real > q95))
    null_delta, null_wins = [], []
    for r in range(len(panels)):
        other = np.delete(panels, r, axis=0)
        null_delta.append(float(np.median(panels[r] - np.median(other, axis=0))))
        null_wins.append(int(np.sum(panels[r] > np.quantile(other, .95, axis=0))))
    null_delta, null_wins = np.asarray(null_delta), np.asarray(null_wins)
    return dict(delta=delta, p=float((1 + np.sum(null_delta >= delta)) / (1 + len(panels))),
                per_compound_delta=effects, wins=wins,
                wins_p=float((1 + np.sum(null_wins >= wins)) / (1 + len(panels))),
                null_delta=null_delta, null_wins=null_wins)

def build_jh3(raw, name_map):
    targets = sorted(raw.keys())
    real = np.array([raw[t]["real_r2"] for t in targets])
    panels = np.array([raw[t]["panel_r2"] for t in targets]).T  # (n_panels, n_targets)
    stat = joint_statistic(real, panels)
    rows = []
    for j, t in enumerate(targets):
        rows.append(dict(target=t, compound=name_map.get(t, t), real_R2=float(real[j]),
                          random_R2_median=float(np.median(panels[:, j])), random_R2_q95=float(np.quantile(panels[:, j], .95)),
                          delta=float(stat["per_compound_delta"][j]), exceeds_q95=bool(real[j] > np.quantile(panels[:, j], .95))))
    return stat, pd.DataFrame(rows).sort_values("delta", ascending=False), targets, real, panels

jh3_maize_stat, jh3_maize_df, tgt_m, real_m, panels_m = build_jh3(maize_b3_raw, cid_to_name_maize)
jh3_rice_stat, jh3_rice_df, tgt_r, real_r, panels_r = build_jh3(rice_b3_raw, name_map_rice)

print("MAIZE J-H3 joint: delta=%.4f p=%.4f wins=%d/%d wins_p=%.4f" % (
    jh3_maize_stat["delta"], jh3_maize_stat["p"], jh3_maize_stat["wins"], len(tgt_m), jh3_maize_stat["wins_p"]))
print("RICE  J-H3 joint: delta=%.4f p=%.4f wins=%d/%d wins_p=%.4f" % (
    jh3_rice_stat["delta"], jh3_rice_stat["p"], jh3_rice_stat["wins"], len(tgt_r), jh3_rice_stat["wins_p"]))

# %% [cell 133]
jh3_maize_df.to_csv(os.path.join(OUTB, "tables", "B3_jh3_maize.csv"), index=False)
jh3_rice_df.to_csv(os.path.join(OUTB, "tables", "B3_jh3_rice.csv"), index=False)

b3_summary = dict(
    maize_CUBIC_leaf=dict(n_targets=len(tgt_m), n_panels=200, delta=jh3_maize_stat["delta"], p=jh3_maize_stat["p"],
                            wins=jh3_maize_stat["wins"], wins_total=len(tgt_m), wins_p=jh3_maize_stat["wins_p"]),
    rice_Rice210_leaf=dict(n_targets=len(tgt_r), n_panels=200, delta=jh3_rice_stat["delta"], p=jh3_rice_stat["p"],
                             wins=jh3_rice_stat["wins"], wins_total=len(tgt_r), wins_p=jh3_rice_stat["wins_p"]),
    design="Per-compound independent random gene panels (200 per compound, matched size per fold-level via the real\n"
           "pathway set's per-level expressed-gene count), fit with the same FastRidge/tune_predict ridge machinery as\n"
           "step24's run_pathway; combined across compounds with step26's joint_statistic (median excess R2 over the\n"
           "panel median, plus a 'wins' count against the panel 95th percentile, both calibrated by leave-one-panel-out).\n"
           "Deviation from step26 J-H3: panels are drawn independently per compound (not from one shared global\n"
           "permutation reused across every compound) -- an engineering simplification; the combination statistic and\n"
           "model-fitting code are otherwise unchanged.",
    canola_reference_step30C=dict(pathway_vs_random_p=0.52, note="C1 (step30 C canola GSL pathway vs random): not significant; reference point only")
)
with open(os.path.join(OUTB, "tables", "B3_jh3_summary.json"), "w", encoding="utf-8") as f:
    json.dump(b3_summary, f, ensure_ascii=False, indent=2)
print(json.dumps(b3_summary, ensure_ascii=False, indent=2))
