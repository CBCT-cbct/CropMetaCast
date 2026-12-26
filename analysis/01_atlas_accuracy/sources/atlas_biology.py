"""Pre-fit, outcome-independent class/network mapping and transcriptome properties."""
from atlas_common import *
from collections import defaultdict, deque
import re
import html

NET = R10 / 'intermediate_layers/pathway_network'
bn = module(NET / 'scripts/build_pathway_network.py', 'atlas_corncyc_source')
CLASSES = ['sugars and sugar alcohols', 'organic acids', 'amino acids and derivatives',
           'fatty acids and lipids', 'nucleotides and bases',
           'phenylpropanoids and other secondary metabolites', 'other or unknown']
AMINO = ('alanine','arginine','asparagine','aspart','cysteine','cystine','glutamine','glutam','glycine',
         'histidine','isoleucine','leucine','lysine','methionine','phenylalanine','proline','serine','threonine',
         'tryptophan','tyrosine','valine','ornithine','citrulline','homoserine','aminobuty','gaba','pipecol',
         'putrescine','spermidine','spermine','glutathione')
SUGAR = ('glucose','glucopyran','fructose','sucrose','raffinose','trehalose','maltose','galactose','galactinol',
         'mannose','xylose','arabinose','ribose','rhamnose','inositol','sorbitol','mannitol','arabitol','xylitol',
         'erythritol','ribitol','cellobiose','gentiobiose','stachyose','melibiose','sedoheptulose','glucosamine',
         'lactose','lactitol','dulcitol','sugar','glycerol')
LIPID = ('oleic','linoleic','linolenic','palmitic','stearic','myristic','lauric','arachid','behenic','palmitoleic',
         'eicos','docosa','docos','fatty acid','erucic','lyso','lpc','lpe','phosphatid','sphing','ceramide',
         'sterol','campesterol','sitosterol','stigmasterol','monoacyl','diacyl','triacyl','mag(','dag(','tag(')
SECONDARY = ('flavon','chalcone','catechin','apigenin','luteolin','tricin','naringenin','quercetin','kaempferol',
             'coumar','ferul','caffe','sinap','cinnam','chlorogenic','anthocyan','lignan','carot','terpen',
             'loganin','zeatin','abscis','jasmon','salicy','indole','benzoxazin')
NUCLEO = ('adenine','adenosine','guanine','guanosine','cytosine','cytidine','uracil','uridine','thymine',
          'thymidine','inosine','xanthine','hypoxanthine','nucleotide','nucleoside','allantoin')
TCA = {'citrate','citricacid','isocitrate','isocitricacid','cisaconitate','cisaconiticacid','2oxoglutarate',
       '2oxoglutaricacid','alphaketoglutaricacid','ketoglutaricacid','succinate','succinicacid','fumarate',
       'fumaricacid','malate','malicacid','dmalicacid','lmalicacid','oxaloacetate','oxaloaceticacid','oxalaceticacid'}


def norm(s):
    s = re.sub(r'[-_\s]*(?:NEG|POS)$', '', str(s), flags=re.I)
    return bn.normalize(html.unescape(s)).strip()


def classify(name):
    s = norm(name)
    if any(t in s for t in LIPID): return CLASSES[3]
    if any(t in s for t in SECONDARY): return CLASSES[5]
    if any(t in s for t in NUCLEO): return CLASSES[4]
    if any(t in s for t in AMINO): return CLASSES[2]
    if any(t in s for t in SUGAR) and not any(t in s for t in ('glucoside','glycoside','glucuronide')): return CLASSES[0]
    if ' acid' in s or any(t in s for t in ('citrate','malate','fumarate','succinate','pyruvate','oxaloacetate','oxoglutarate','gluconate','quinate')):
        return CLASSES[1]
    return CLASSES[6]


def feature_state(X, kind):
    if kind != 'tmm_log2': return rc.feature_fit(X, kind)
    x = np.asarray(X, float)
    mean, sd = x.mean(0), x.std(0)
    return dict(mean=mean, scale=np.where(sd > 1e-6, sd, 1), keep=(sd > 1e-6) & ((x > 1).mean(0) >= .5))


def main():
    assert not (OUT / 'freeze_record.json').exists()
    progress('prefreeze_biological_mappings')
    compounds, proteins, enzrxns, reactions, genes, manifest, gim, gre, tm = bn.load_corncyc()
    pathways = bn.parse_biocyc_dat(Path(bn.RAW) / 'pathways.dat')
    expanded, expansion_stats = bn.expand_reaction_compounds(reactions, compounds, bn.build_class_instances(compounds))
    currency = set(pd.read_csv(NET / 'currency_metabolites.txt', sep='\t').compound_id)
    nc = {r: cs-currency for r, cs in expanded.items()}
    cr = defaultdict(set)
    for rid, cs in nc.items():
        for cid in cs: cr[cid].add(rid)
    edges = pd.read_csv(NET / 'gene_reaction_edges.csv').fillna('')
    rg = {k: set(v) for k, v in edges.groupby('reaction_id').v5_gene_id}
    v5v4 = defaultdict(set)
    for r in edges.itertuples():
        v5v4[r.v5_gene_id].update(x for x in str(r.v4_gene_id).split(';') if x)
    old = pd.read_csv(NET / 'compound_mapping.csv').fillna('')
    oldmap = {norm(r.cubic_name): r for r in old.itertuples()}
    aliases = {'d glucose':'glucose','d malic acid':'malic acid','trans aconitic acid':'aconitic acid',
               'd glucose 6 phosphate':'glucose 6 phosphate', 'glycerol 1 phosphate':'glycerol3 phosphate',
               'linoleic acid 18:2':'linoleic acid','isocitrate':'isocitric acid','pyruvate':'pyruvic acid',
               'gluconate':'gluconic acid','quinate':'quinic acid','oxaloacetic acid':'oxalacetic acid',
               'pipecolate':'pipecolic acid','oxoproline':'oxo proline'}
    for k in list(oldmap):
        if k.startswith('l '): aliases.setdefault(k[2:], k)
        else: aliases.setdefault('l '+k, k)
    lookup = defaultdict(set)
    for cid, d in compounds.items():
        for s in [cid] + d.get('COMMON-NAME', []) + d.get('SYNONYMS', []):
            for n in bn.acid_base_variants(norm(bn.clean_ref(s))): lookup[n].add(cid)

    def mapping(name):
        s = norm(name)
        s = aliases.get(s, s)
        if s in oldmap:
            r = oldmap[s]
            ids = {c for c in re.split(r'[;|,]\s*', r.compound_ids) if c in compounds}
            return ids, 'locked_stage10:'+r.status, r.note
        ids = set()
        for n in bn.acid_base_variants(s): ids |= lookup.get(n, set())
        if len(ids) == 1: return ids, 'unique_lexical_or_acid_base', ''
        return set(), 'ambiguous' if ids else 'unmapped', 'No new stereochemistry or biochemical override.'

    central = {'SUCROSE', 'GLC-6-P', 'GLC-6-P-BETA', 'PYRUVATE', '2-KETOGLUTARATE'} & set(compounds)
    for name in ('Sucrose', 'Glucose-6-phosphate', 'Pyruvic acid', '2-oxoglutaric acid'):
        central |= mapping(name)[0]
    # Compound distance: each non-currency co-participant transition costs one reaction.
    dist = {c: 0 for c in central}
    queue = deque(sorted(central))
    visited_rx = set()
    while queue:
        c = queue.popleft()
        for rid in sorted(cr.get(c, ())):
            if rid in visited_rx: continue
            visited_rx.add(rid)
            for c2 in nc[rid]:
                if c2 not in dist:
                    dist[c2] = dist[c]+1
                    queue.append(c2)
    property_rows, maprows, classrows = [], [], []
    for ds in DATASETS:
        D = load(ds)
        st = feature_state(D['X'], D['x_kind']) if D['has_T'] else None
        gene_index = defaultdict(list)
        for i, g in enumerate(D['gene_names']): gene_index[re.sub(r'_T\d+$', '', g)].append(i)
        pathway_sets = {}
        for cid, name in zip(D['targets'], D['compounds']):
            ids, status, note = mapping(name) if ds != 'Rice210' else (set(), 'NA_no_identity_or_equivalent_RiceCyc_mapping', '')
            cls = classify(name)
            central_h2 = cls == CLASSES[0] or re.sub('[^a-z0-9]', '', norm(name)) in TCA
            classrows.append(dict(dataset=ds, compound_id=cid, compound=name, chemical_class=cls,
                                  central_carbon=central_h2, class_rule='atlas_biology.classify; fixed before fitting',
                                  classyfire_superclass=None, classyfire_class=None, classyfire_status='pending_public_reference_lookup'))
            row = dict(dataset=ds, compound_id=cid, compound=name, chemical_class=cls, central_carbon=central_h2,
                       genes_1step=None, genes_2step=None, log_genes_1step=None, log_genes_2step=None,
                       number_reactions=None, metabolism=None, central_carbon_distance=None,
                       pathway_median_log_expression=None, pathway_median_cv=None, pathway_expressed_fraction=None,
                       expressed_pathway_genes=None, pathway_status=status)
            g1, g2, cols = set(), set(), set()
            if ids:
                dr, direct = bn.bfs_reaction_distances(expanded, nc, cr, ids, max_hop=1)
                for r, d in dr.items():
                    g2 |= rg.get(r, set())
                    if d == 0: g1 |= rg.get(r, set())
                for gene in g2:
                    gn = v5v4[gene] if ds == 'UNPUB' else {gene}
                    for g in gn:
                        if len(gene_index.get(g, [])) == 1: cols.update(gene_index[g])
                pn = set()
                for rid in direct:
                    for p in reactions[rid].get('IN-PATHWAY', []): pn.add(bn.clean_ref(p))
                # Keep dual membership explicit; no unsupported primary/secondary assignment.
                ptext = ' '.join(' '.join(pathways.get(p, {}).get('TYPES', []) + pathways.get(p, {}).get('COMMON-NAME', [])) for p in pn).lower()
                metabolism = 'secondary' if any(x in ptext for x in ('secondary','flavonoid','phenylpropanoid','alkaloid','terpenoid')) else 'primary' if cls in CLASSES[:5] and pn else None
                row.update(genes_1step=len(g1), genes_2step=len(g2), log_genes_1step=np.log1p(len(g1)),
                           log_genes_2step=np.log1p(len(g2)), number_reactions=len(direct), metabolism=metabolism,
                           central_carbon_distance=min((dist[x] for x in ids if x in dist), default=None))
                if D['has_T']:
                    cs = sorted(cols)
                    if cs:
                        x = np.asarray(D['X'][:, cs], float)
                        abundance = np.expm1(x) if D['x_kind'] == 'tpm' else np.exp2(x)-1
                        mean = abundance.mean(0)
                        cv = np.divide(abundance.std(0), mean, out=np.full(len(cs), np.nan), where=mean>0)
                        row.update(pathway_median_log_expression=float(np.median(np.median(x, axis=0))),
                                   pathway_median_cv=float(np.nanmedian(cv)))
                    passed = int(st['keep'][cs].sum())
                    row.update(expressed_pathway_genes=passed, pathway_expressed_fraction=passed/len(g2) if g2 else None)
            pathway_sets[cid] = sorted(cols)
            property_rows.append(row)
            maprows.append(dict(dataset=ds, compound_id=cid, compound=name, corncyc_compound_ids=';'.join(sorted(ids)),
                status=status, note=note, genes_1step=';'.join(sorted(g1)), genes_2step=';'.join(sorted(g2)),
                expression_columns=';'.join(map(str, sorted(cols)))))
        write(OUT / f'setup/{ds}/pathway_sets.json', pathway_sets)
    pd.DataFrame(maprows).to_csv(OUT / 'tables/compound_pathway_mapping.csv', index=False)
    pd.DataFrame(classrows).to_csv(OUT / 'tables/class_mapping.csv', index=False)
    pd.DataFrame(property_rows).to_csv(OUT / 'setup/properties_P3_P5.csv', index=False)
    write(OUT / 'audit/biology_mapping.json', dict(confidentiality=NOTICE, created_at=now(),
        rows=len(maprows), mapped=sum(bool(x['corncyc_compound_ids']) for x in maprows),
        class_expansion=expansion_stats, central_reference_ids=sorted(central), currency_list_sha256=sha(NET / 'currency_metabolites.txt'),
        rules=dict(mapping='Locked baseline overrides first, exact normalized name/synonym and acid/anion unique hits next; ambiguous identities NA.',
                   currency='Locked baseline list unchanged; currency participants cannot bridge reaction paths.',
                   P4='Direct reaction genes have distance 1; next adjacent reaction genes distance 2. Natural log(1+count).',
                   P5='Median per-gene median log expression and raw-abundance CV; denominator all two-step network genes, including absent IDs.',
                   rice='Locked flag-leaf panel has anonymous feature identifiers; no validated compound/RiceCyc cross-reference in cited data. P4/P5 NA.')))
    progress('prefreeze_biological_mappings_complete', mapped_compounds=sum(bool(x['corncyc_compound_ids']) for x in maprows))
    print(json.dumps(dict(stage='biology_mapping_complete', compounds=len(maprows), mapped=sum(bool(x['corncyc_compound_ids']) for x in maprows))))


if __name__ == '__main__': main()
