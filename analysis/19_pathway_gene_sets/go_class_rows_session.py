"""Recorded analysis session (class-matched association with GO function sets: result rows).

The cells below are the Python cells of the interactive session that produced Supplementary Table 9d, in the order in which
they were run. Cells that only managed remote jobs, transferred files or drew draft figures are omitted;
remote steps are noted where their outputs are read back. Paths follow the folder conventions of
analysis/README.md.
"""
# %% [cell 4147]

W28 = r"work/go_replication"
res = json.load(open(os.path.join(W28, "out", "go_results.json")))
for k in ["primary_maize_cubic_leaf", "S1_rice_seed", "S2_rice_leaf_posthoc"]:
    v = res[k]; print(k, v["n_genes_universe"], v["set_sizes_raw"], v["set_sizes_disjoint"], v["genes_removed_shared"], v["class_sizes"])
rows = pd.read_csv(os.path.join(W28, "out", "go_class_rows.csv"))
print(rows[["analysis", "cls", "n", "matched", "row_mean_other", "diag_minus_row"]].round(4).to_string(index=False))

# %% [cell 4148]

import shutil
m = res["primary_maize_cubic_leaf"]; a, u = m["order_adjusted"]["stat"], m["unadjusted"]["stat"]
s1, s2 = res["S1_rice_seed"]["stat"], res["S2_rice_leaf_posthoc"]["stat"]
R = rows.set_index(["analysis", "cls"]).diag_minus_row
f = lambda x: f"{x:+.4f}"
rep = f"""# Association between metabolites of a chemical class and genes of matching function (GO replication test)

Protocol protocol_go_replication_v1.md (sha {res['protocol_sha256'][:8]}), locked before computing any maize results. Script go_class_association.py (sha {res['script_sha256'][:8]}).

## Question
Does a metabolite of a given chemical class associate more strongly with genes of the corresponding GO function, and more weakly with genes of other functions? The statistic D_bal is the average association difference between "same-class pairs" and "different-class pairs", with association measured by |r|. The null distribution is obtained from 10,000 permutations of the class labels.

## Main test: maize CUBIC leaf (390 lines, injection order corrected)
- D_bal = {a['D_bal']:.4f}, p = {a['p']:.3f}, **does not reach 0.05, judged as not replicated**.
- By category (same-class minus different-class): carbohydrates {f(R[('maize_leaf_order_adjusted','carbohydrate')])}, organic acids {f(R[('maize_leaf_order_adjusted','organic_acid')])}, amino acids {f(R[('maize_leaf_order_adjusted','amino_acid')])}.
- Without injection-order correction, D_bal = {u['D_bal']:.4f}, p = {u['p']:.3f}. Injection order affects both the expression-based prediction and the metabolites, so per protocol the corrected result is authoritative.

## Supplementary analysis (descriptive)
- Rice seed (leaf expression vs. seed metabolites, differing tissue and year): D_bal = {s1['D_bal']:.4f}, p = {s1['p']:.2f}, no same-class advantage.
- Rice leaf rerun with mass rules (post-hoc analysis): D_bal = {s2['D_bal']:.4f}, p = {s2['p']:.3f}.

## Conclusion
Function-matched genes contribute only a small additional association: the |r| difference between same-class and different-class pairs is about 0.002-0.005, and the main maize leaf test p = {a['p']:.2f} does not reach significance. This is consistent with the earlier conclusion: predictive information is spread across the whole genome, and genes on the metabolic pathway have no special status. This is reported as a negative replication in the paper, with no further rule-switching tests.
"""
open(os.path.join(W28, "out", "results_summary_go_replication.md"), "w", encoding="utf-8").write(rep)
for fn in ["results_summary_go_replication.md", "go_results.json", "go_class_rows.csv"]:
    shutil.copy(os.path.join(W28, "out", fn), fn)
shutil.copy(os.path.join(W28, "go_class_association.py"), "go_class_association.py")
print(rep)
