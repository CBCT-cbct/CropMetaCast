"""Finalize public taxonomy links, verify inherited inputs, and freeze exactly once."""
from atlas_common import *
import shutil
import re


def finalize_taxonomy():
    assert (OUT / 'audit/public_taxonomy.json').exists()
    assert (OUT / 'audit/public_taxonomy_fallback.json').exists()
    bn = module(R10 / 'intermediate_layers/pathway_network/scripts/build_pathway_network.py','atlas_lock_corncyc')
    compounds = bn.parse_biocyc_dat(Path(bn.RAW) / 'compounds.dat')
    pubchem_keys = read(OUT/'ref/public_pubchem_keys.json')
    mapping = pd.read_csv(OUT / 'tables/compound_pathway_mapping.csv').fillna('')
    classes = pd.read_csv(OUT / 'tables/class_mapping.csv')
    records = []
    for r in mapping.itertuples():
        ids = [x for x in r.corncyc_compound_ids.split(';') if x]
        tax,keys,cids = [],[],[]
        for cid in ids:
            d = compounds[cid]
            ks = [bn.clean_ref(v).replace('InChIKey=','') for v in d.get('INCHI-KEY',[])]
            keys.extend(ks)
            pcs = re.findall(r'PUBCHEM "(\d+)"',' '.join(d.get('DBLINKS',[])))
            cids.extend(pcs)
            ks = sorted(set(ks+[pubchem_keys[p] for p in pcs if p in pubchem_keys]))
            options = set()
            for key in ks:
                path = OUT / 'ref/public_classyfire' / (key+'.json')
                if path.exists():
                    t = read(path)
                    options.add(((t.get('superclass') or {}).get('name'),(t.get('class') or {}).get('name')))
            if len(options)==1: tax.append(next(iter(options)))
        valid = bool(ids) and len(tax)==len(ids) and len(set(tax))==1 and all(tax[0])
        records.append(dict(dataset=r.dataset,compound_id=r.compound_id,
            classyfire_superclass=tax[0][0] if valid else None,classyfire_class=tax[0][1] if valid else None,
            classyfire_status='mapped_by_public_reference_InChIKey' if valid else 'NA_unmapped_structure' if not ids else 'NA_no_complete_unambiguous_taxonomy',
            inchikeys=';'.join(sorted(set(keys))),pubchem_cids=';'.join(sorted(set(cids)))))
    cf = pd.DataFrame(records)
    classes = classes.drop(columns=[c for c in classes if c.startswith('classyfire_')]).merge(cf,on=['dataset','compound_id'],validate='one_to_one')
    classes.to_csv(OUT / 'tables/class_mapping.csv',index=False)
    props = pd.read_csv(OUT / 'tables/properties_all.csv')
    props = props.merge(cf,on=['dataset','compound_id'],validate='one_to_one')
    props.to_csv(OUT / 'setup/properties_P1_P5.csv',index=False)
    props.to_csv(OUT / 'tables/properties_all.csv',index=False)
    completed = read(OUT/'audit/properties_completed.json')
    completed.update(properties_sha256=sha(OUT/'setup/properties_P1_P5.csv'),
                     frozen_property_path='setup/properties_P1_P5.csv',P3b_finalized_at=now())
    write(OUT/'audit/properties_completed.json',completed)
    write(OUT / 'audit/final_mapping_coverage.json',dict(confidentiality=NOTICE,created_at=now(),
        mapped_compounds=int(mapping.corncyc_compound_ids.ne('').sum()),classyfire_classified=int(cf.classyfire_class.notna().sum()),
        total_compounds=len(cf),classyfire_na=int(cf.classyfire_class.isna().sum())))


def source_checks():
    checks,paths = [],set()
    prior = read(OUT / 'audit/preflight.json')
    for entry in prior['references']:
        path = Path(entry['path'])
        actual = sha(path)
        checks.append(dict(path=str(path),expected=entry['sha256'],actual=actual,passed=actual==entry['sha256']))
        paths.add(path)
    r17freeze = read(R17 / 'setup/design_freeze_stageA.json')
    for ds in ('WiDiv','Rice210'):
        for file in (f'data_{ds}.npz',f'design_{ds}.json',f'boot_{ds}.npy'):
            path = R17 / 'setup' / file
            actual = sha(path)
            checks.append(dict(path=str(path),expected=r17freeze['files'][file],actual=actual,passed=actual==r17freeze['files'][file]))
            paths.add(path)
    for path,expected in read(R20 / 'freeze_record.json')['files'].items():
        p = Path(path)
        if not p.is_absolute(): p = R20/p
        actual = sha(p)
        checks.append(dict(path=str(p),expected=expected,actual=actual,passed=actual==expected))
        paths.add(p)
    for record in read(OUT / 'audit/genotype_caches.json')['caches']: paths.add(Path(record['source']))
    paths.update([DATA/'meta/step3/cubic_leaf_metabolome85_log2.csv',
                  DATA/'results/cubic_T_log1pTPM_390lines.npz',DATA/'results/analysis_set_and_frozen_scores.csv',
                  DATA/'meta/step4/grm_1379.npy',DATA/'meta/step4/grm_1379_ids.txt',
                  R8K/'kernel_data.npz',R8K/'grm_kernel.npy',R8K/'clusters_kernel.csv',
                  R8K/'partitions_kernel_random.json',R8K/'partitions_kernel_genetic.json',
                  R8K/'seed_acquisition_times_QC_only.csv',
                  MZ/'reports/step5_20261010/sucrose/cubic_leaf_injection_metadata.csv'])
    net = R10 / 'intermediate_layers/pathway_network'
    paths.update(net/p for p in ['compound_mapping.csv','gene_reaction_edges.csv','currency_metabolites.txt','scripts/build_pathway_network.py'])
    paths.update((MZ/'data/optimization_pathways/raw/corncyc8').glob('*.dat'))
    for mod in list(sys.modules.values()):
        path = getattr(mod,'__file__',None)
        if path and (str(DATA).lower() in str(path).lower() or str(MZ).lower() in str(path).lower()): paths.add(Path(path))
    paths.update(R10/'label_cleaning/scripts'/p for p in ['stage10_l2.py','stage10_data.py','stage10_confounding.py','stage10_heritability.py'])
    paths.update([R17/'scripts/cv_linear.py',R17/'scripts/cv_core.py',R20/'scripts/segment_part_a.py'])
    for p in paths:
        assert not re.search(r'(?:step|[/\\]r)(?:12|18)(?:[_/\\.]|$)',str(p),re.I), 'Prohibited blinded input path'
    result = dict(confidentiality=NOTICE,created_at=now(),status='PASS' if all(x['passed'] for x in checks) else 'FAIL',checks=checks)
    write(OUT / 'gates/R24_sources.json',result)
    assert result['status']=='PASS', 'Inherited fixed-source mismatch; inspect audit before proceeding'
    return {str(p):sha(p) for p in sorted(paths) if p.is_file()}


def main():
    assert not (OUT / 'freeze_record.json').exists(), 'Never overwrite a freeze'
    assert read(OUT / 'gates/R24_adapters.json')['status']=='PASS'
    assert read(OUT / 'gates/R24_synthetic_workers.json')['status']=='PASS'
    assert read(OUT / 'gates/R24_synthetic_pipeline.json')['status']=='PASS'
    assert read(OUT / 'gates/R24_scheduler.json')['status']=='PASS'
    assert not list((OUT/'results').rglob('*.npz')), 'Real predictions must not predate freeze'
    assert read(OUT / 'audit/properties_completed.json')['prediction_fits']==0
    progress('prefreeze_integrity_review')
    finalize_taxonomy()
    sources = source_checks()
    task = (ROOT/'TASK_20261110-33_atlas_r2.md').read_text(encoding='utf-8-sig')
    hypotheses = [line for line in task.splitlines() if re.match(r'- H[1-7] \(',line)]
    assert len(hypotheses)==7
    decision = (OUT/'lead_decision_20261110.md').read_text(encoding='utf-8-sig')
    settings = dict(confidentiality=NOTICE,task='TASK_20261110-33_atlas_r2',registered_at=now(),
        prespecification='All P1-P5 computed before predictive analysis within the same cycle; no prediction result viewed.',
        hypotheses_unchanged=hypotheses,lead_decision_unchanged=decision,
        precedence='The lead analyst decision overrides the original brief wherever they differ.',
        cohorts=read(OUT/'audit/data_preparation.json')['datasets'],
        eligibility='All finite nonconstant compounds within missingness thresholds; standards/artefacts and derived indices excluded; all fixed Rice flag-leaf features retained; unpublished-source features retain separate row IDs.',
        labels='Observed labels only, never imputed. CUBIC fixed cubic-spline L1 and WiDiv fixed OLS L1 refitted within each training split; Rice and unpublished-source log2 labels. No whole-cohort-cleaned labels used for CV.',
        models=dict(G='REMLX with fixed extensions and standard GRM; training-only GRM adapter unchanged.',
            T='CUBIC prep_T and exported FINE_ALPHAS, normalized pooled inner MSE and first minimum, no extension. Other cohorts unchanged fraction grid/tuning and extensions.',
            stack='Unchanged R17 guarded NNLS on training-only inner OOF G/T predictions; same outer training labels and evaluation targets across arms.',
            kernel='G only; inherited R16 genetic relatedness exclusion, training cleaning after exclusion and evaluation cleaning on original outer training rows.',
            PC10='Top ten PCs of training-standardized T using training Gram eigensystem and cross-kernel projection; same ridge tuning as T.'),
        properties=dict(P1_P5=read(OUT/'audit/property_computation_choices.json'),
            P3='Deterministic fixed class table; unknown identities remain other or unknown.',
            P3b='Public CornCyc catalogue ClassyFire lookup via InChIKey, independent of study compound selections. Complete unanimous taxonomy required for merged target nodes; otherwise NA. PubChem identifiers retained. Descriptive only.',
            pathway=read(OUT/'audit/biology_mapping.json')['rules'],
            P7='Within each outer training set, EMMAX-style null-REML whitened single-marker regression, observed labels only. Training call >=0.9, MAF >=0.05, training-mean imputation. Maximum GLS partial variance share zy^2/(zz*yy), mean across outer folds. Same rotated-intercept algebra as fixed mlp/prior_gblup.emmax_scan; no test labels or test genotypes used for marker QC/scan.'),
        H3_details=dict(partition='random',eligibility='At least ten expressed pathway genes in every outer/inner training feature set; recorded before freeze.',
            random_sets=200,calibration_set_number=201,seed=SEED,
            stream='One seeded random-gene permutation stream per dataset and source compound index. Sets 1..201 sampled sequentially. Each training split takes its first k passing genes, k equal to its passing pathway-gene count. Same priorities across folds, training filters only.',
            tuning='Same ridge preprocessing, alpha rule and partitions for pathway and random sets; no all-gene fallback.',
            percentile='numpy linear 95th percentile; strict exceeds; each source compound counted once.'),
        statistics=dict(primary_partition='random for all hypothesis tests; random and genetic both reported in atlas.',
            association='Two-sided Spearman; H7 residualized rank correlation controlling rank(h2), intercept, and class indicators, t p-value with residual degrees of freedom. Complete cases; constant/underidentified tests not testable.',
            H2='Two-sided unpaired Wilcoxon rank-sum via Mann-Whitney U, auto exact/asymptotic rule; effect median gap central minus median gap other. Sugars/sugar alcohols and explicit TCA acid names; trans-aconitate excluded from TCA per R10 mapping.',
            bootstrap_compounds=10000,bootstrap_predictions=2000,
            bootstrap_groups='Locked Ward-50 groups of each dataset; inherited bootstrap seeds; percentile CI; missing evaluation labels omitted.',
            bootstrap_seeds='Deterministic SHA256 seeds of dataset, hypothesis and fixed seed; within-bootstrap ranks recalculated.',
            family=list(('H2','H3','H5','H6-G','H6-T','H7a','H7b')),
            H1='Sanity check outside Holm, nominal p with original sign/replication rule; primary CUBIC kernel.',
            H4='Per-dataset threshold verdict; cross-dataset summary is primary CUBIC leaf threshold verdict, with every other dataset reported.',
            H6='CUBIC only. Original requirement of same sign in at least two other datasets is retained; insufficient replication cannot yield supported.',
            missing_tests='Only testable hypotheses enter Holm; all untestable hypotheses remain in reports.'),
        null=dict(sequence='Freeze -> compute/store Step1 and in-fold properties, no Step3 real tests -> D4 null gate and H3 calibration -> real Step3 only on PASS.',
            scope=['H1','H2','H5','H6-G','H6-T','H7a','H7b'],permutations=200,seed=SEED,
            outcomes='All R2 and Pearson/normalized-r outcome columns permuted jointly; properties unchanged; primary random partition.',
            family='Within permutation, Holm over testable property hypotheses in D3. H1 nominal counts outside familywise indicator; H3 separate calibration; H4 excluded.',
            storage='Per-permutation any-Holm-significant indicator, per-hypothesis rejection counts and gate summaries only; no unpermuted test results.',
            limits=dict(any_holm_fraction_at_most=.10,h3_calibration_p_strictly_above=.01)),
        resources=dict(max_processes=3,controller=1,workers=2,blas_threads=1,max_process_bytes=3*1024**3,
            start_gate='Fewer than three other heavy analyst tasks, grouped by task-folder process metadata; unidentified busy processes counted separately. CPU sample at least half one core over three seconds.',
            execution='Local only; native Windows Job Object hard commitment cap and below-normal priority; other users processes untouched.',temp=str(OUT/'tmp')),
        reporting='Numbers generated by scripts from result files. All reports carry confidentiality notice; no per-line values printed or uploaded.',
        sequence_evidence=dict(properties_sha256=sha(OUT/'setup/properties_P1_P5.csv'),
                              class_mapping_sha256=sha(OUT/'tables/class_mapping.csv'),
                              compound_pathway_mapping_sha256=sha(OUT/'tables/compound_pathway_mapping.csv')))
    write(OUT/'protocol_atlas.json',settings)
    md = NOTICE+'\n\n# Protocol (pre-specified)\n\n'+ '\n'.join(hypotheses)+'\n\n'+decision+'\n\n## Operational details fixed before prediction fitting\n\n```json\n'+json.dumps(clean(settings),ensure_ascii=False,indent=2)+'\n```\n'
    (OUT/'protocol_atlas.md').write_text(md,encoding='utf-8')
    scripts = {str(p.relative_to(ROOT)):sha(p) for p in sorted((OUT/'scripts').glob('atlas_*.py'))}
    data = {str(p.relative_to(ROOT)):sha(p) for p in sorted((OUT/'setup').rglob('*')) if p.is_file() and not p.name.endswith('.tmp')}
    for p in [OUT/'protocol_atlas.md',OUT/'protocol_atlas.json',OUT/'tables/class_mapping.csv',OUT/'tables/compound_pathway_mapping.csv',OUT/'lead_decision_20261110.md']:
        data[str(p.relative_to(ROOT))] = sha(p)
    reference_hashes = {str(p.relative_to(ROOT)):sha(p) for p in sorted((OUT/'ref').rglob('*')) if p.is_file()}
    record = dict(status='FROZEN',frozen_at=now(),confidentiality=NOTICE,scripts=scripts,data=data,
                  public_references=reference_hashes,sources=sources,prediction_fits_before_freeze=0,real_tests_before_freeze=0,
                  property_record=read(OUT/'audit/properties_completed.json'),mapping_record=read(OUT/'audit/final_mapping_coverage.json'))
    write(OUT/'freeze_record.json',record)
    progress('frozen_ready_for_predictions',real_label_fits=0,real_hypothesis_tests=0)
    s = read(OUT/'status.json');s['freeze_exists']=True;write(OUT/'status.json',s)
    print(json.dumps(dict(stage='freeze_complete',status='FROZEN',scripts=len(scripts),data_files=len(data),source_files=len(sources))))


if __name__=='__main__':
    if sys.argv[1:]==['sources']:
        records = source_checks()
        print(json.dumps(dict(stage='source_verification',source_files=len(records),status='PASS')))
    else: main()
