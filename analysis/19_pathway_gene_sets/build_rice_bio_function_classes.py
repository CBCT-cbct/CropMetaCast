"""Rice210 pathway analysis: compound-to-function classes for GS2, fixed before the test (2026-11-12).

Reads compound names and Dataset S1 classes only (no metabolite or expression values).
The Dataset S1 class labels are not used as-is: several are chemically wrong for this
purpose (hydroxycinnamic acids filed as 'Organic acid', phenolamides as 'Polyamine',
adenine as 'Vitamin'), and some putative identifications are implausible in rice
(e.g. progesterone, cafestol, vitamin A). Assignment rules below are explicit.
"""
import os, json
import pandas as pd

OUT = os.path.dirname(os.path.abspath(__file__))
BASE = "maize_project"
SETUP = "work/atlas/out/setup/Rice210"
NAMES = os.path.join(BASE, "reports/step17_20261104/replication/rice210_names/rice210_names_with_Gong2013_S1_20261112.csv")

# function class -> GO BP terms whose union (array genes with coordinates) is the class function set
FUNCTION_SETS = {
    "phenylpropanoid": ["GO:0009698", "GO:0009699"],
    "amino_acid": ["GO:0006520", "GO:0008652"],
    "nucleotide": ["GO:0009117", "GO:0009116"],
    "lipid": ["GO:0006631", "GO:0006644"],
    "vitamin": ["GO:0006766"],
    "terpenoid": ["GO:0006720", "GO:0006721"],
}
S1_TO_FUNCTION = {"Flavonoid": "phenylpropanoid", "Anthocyanin": "phenylpropanoid", "Polyphenol": "phenylpropanoid",
                  "Phenylpropanoids": "phenylpropanoid", "Polyamine": "phenylpropanoid",  # all five are hydroxycinnamoyl phenolamides
                  "Amino acid": "amino_acid", "Nucleotide": "nucleotide",
                  "Fatty acid": "lipid", "LysoPC": "lipid", "Phosphatidylcholine": "lipid"}
# name-level overrides (exact final_name -> function class or None = excluded)
NAME_OVERRIDES = {
    "Caffeic acid": "phenylpropanoid", "Sinapic acid": "phenylpropanoid", "Caffeic aldehyde": "phenylpropanoid",
    "Limocitrin O-hexoside": "phenylpropanoid", "Phenylpyruvic acid": "amino_acid",
    "Adenine": "nucleotide", "Choline": None, "Vitamin A": None,
    "D-Pantothenic acid": "vitamin", "Pyridoxine O-hexoside": "vitamin", "Vitamin B2": "vitamin", "Thiamin": "vitamin",
    "Gibberellin A12": "terpenoid", "Gibberellin A15": "terpenoid", "Kolavic acid": "terpenoid",
    "Geranyl acetate": None, "AKD 2B1": None,
    # amines and a dipeptide filed under 'Amino acid' in Dataset S1: excluded from the amino-acid class
    "L-Tyramine": None, "3-Methoxytyramine": None, "N-hydroxy tryptamine": None, "Tryptamine": None, "Leu-pro": None,
}
MIN_CLASS_SIZE = 3


def main():
    md = json.load(open(os.path.join(SETUP, "metadata.json"), encoding="utf-8"))
    comp2target = dict(zip(md["compounds"], md["targets"]))
    names = pd.read_csv(NAMES)
    leaf = names[(names.tissue == "flag_leaf")].copy()
    leaf["final_name"] = leaf.final_name.fillna("").astype(str).str.strip()
    leaf = leaf[leaf.final_name.ne("")]
    rows = []
    for _, r in leaf.iterrows():
        nm, s1 = r.final_name, str(r.S1_class)
        if nm in NAME_OVERRIDES:
            fc, rule = NAME_OVERRIDES[nm], "name_override"
        elif s1 in S1_TO_FUNCTION:
            fc, rule = S1_TO_FUNCTION[s1], "S1_class"
        else:
            fc, rule = None, "no_function_class"
        rows.append(dict(feature_id=r.feature_id, target=comp2target.get(r.feature_id), name=nm, S1_class=s1,
                         function_class=fc or "", rule=rule))
    fc = pd.DataFrame(rows)
    sizes = fc[fc.function_class.ne("")].function_class.value_counts()
    small = set(sizes[sizes < MIN_CLASS_SIZE].index)
    fc.loc[fc.function_class.isin(small), "rule"] = "class_below_min_size"
    fc.loc[fc.function_class.isin(small), "function_class"] = ""
    fc.to_csv(os.path.join(OUT, "compound_function_classes.csv"), index=False)
    go = json.load(open(os.path.join(OUT, "go_bp_sets_all_evidence.json")))
    fsets = {c: sorted(set().union(*[set(go.get(t, [])) for t in terms])) for c, terms in FUNCTION_SETS.items()}
    json.dump(dict(terms=FUNCTION_SETS, genes=fsets), open(os.path.join(OUT, "function_sets.json"), "w"))
    print(json.dumps(dict(class_sizes=fc[fc.function_class.ne("")].function_class.value_counts().to_dict(),
                          set_sizes={c: len(v) for c, v in fsets.items()},
                          missing_terms=[t for ts in FUNCTION_SETS.values() for t in ts if t not in go])))


if __name__ == "__main__":
    main()
