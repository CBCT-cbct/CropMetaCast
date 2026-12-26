"""Repair H7's fixed tier-1 cohort filter; preserve every original output.

This is an implementation correction of the fixed tier==1 target definition.
The H7 function is loaded from rice_bio_secondary.py and only its cohort assignment is
replaced. All statistics, permutations, seeds, bootstrap logic and outputs stay
unchanged. Invoke after the active secondary supervisor has finished.
"""
from __future__ import annotations
import ast
import copy
import importlib.util
from pathlib import Path
import shutil

SCRIPT=Path(__file__).resolve().parent/'rice_bio_secondary.py'
EXPECTED_SOURCE_SHA256='41c75687cc1be89bef848e89866f2b7da0219a28c9ad480250eb0a0037989a96'
spec=importlib.util.spec_from_file_location('rice_bio_secondary_h7_frozen_scope',SCRIPT)
secondary=importlib.util.module_from_spec(spec)
spec.loader.exec_module(secondary)

def main():
    secondary.guard()
    assert secondary.sha(SCRIPT)==EXPECTED_SOURCE_SHA256,'Review H7 scope patch against changed secondary source'
    np,pd,stats=secondary.libs()
    manifest_path=secondary.OUT/'audit/h7_scope_correction.json'
    if manifest_path.exists():
        previous=secondary.read(manifest_path)
        if previous.get('status')=='PASS':
            for entry in previous['corrected_outputs']:
                assert secondary.sha(secondary.ROOT/entry['path'])==entry['sha256'],'Corrected H7 output changed'
            print('H7 fixed-scope correction already PASS; outputs verified')
            return
    mapping=pd.read_csv(secondary.ROOT/'inputs/compound_kegg_map.csv')
    properties=pd.read_csv(secondary.OUT/'setup/properties_P3_P5.csv')
    frozen_ids=set(mapping.loc[mapping.tier.eq(1),'target'])
    old_ids=set(properties.loc[properties.genes_2step.gt(0),'compound_id'])
    assert len(frozen_ids)==54 and frozen_ids<=old_ids
    removed=sorted(old_ids-frozen_ids)
    assert removed==['M00289','M00457'],'Unexpected cohort mismatch; investigate before repair'
    backup=secondary.OUT/'audit/h7_scope_original_20261112'
    backup.mkdir(parents=True,exist_ok=True)
    original=[]
    for relative in ['out/tables/h7_rice.csv','out/tables/h7_rice_D4_null.csv','out/secondary/h7_rice_checkpoint.json']:
        path=secondary.ROOT/relative
        target=backup/path.name
        if target.exists():
            expected=secondary.sha(target)
        else:
            shutil.copy2(path,target);expected=secondary.sha(path)
        assert secondary.sha(target)==expected
        original.append(dict(path=str(target.relative_to(secondary.ROOT)),sha256=expected))
    tree=ast.parse(SCRIPT.read_text(encoding='utf-8-sig'))
    nodes=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='h7']
    assert len(nodes)==1
    function=nodes[0]
    keep=[node for node in function.body if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='keep']
    assert len(keep)==1 and ast.unparse(keep[0].value)=='new.genes_2step.gt(0)'
    before=copy.deepcopy(function)
    replacement=ast.parse('new.compound_id.isin(_frozen_tier1_ids)',mode='eval').body
    keep[0].value=ast.copy_location(replacement,keep[0].value)
    namespace=dict(secondary.__dict__,_frozen_tier1_ids=frozen_ids)
    ast.fix_missing_locations(function)
    audit=dict(status='RUNNING',started_at=secondary.now(),implementation_fix=True,
        authorization='Root authorized exact fixed tier==1 implementation correction before rerun',
        source_sha256=secondary.sha(SCRIPT),utility_sha256=secondary.sha(__file__),
        input_mapping_sha256=secondary.sha(secondary.ROOT/'inputs/compound_kegg_map.csv'),
        unchanged_properties_sha256=secondary.sha(secondary.OUT/'setup/properties_P3_P5.csv'),
        original_cohort_count=len(old_ids),corrected_cohort_count=len(frozen_ids),
        original_cohort_ids=sorted(old_ids),corrected_cohort_ids=sorted(frozen_ids),
        removed_target_ids=removed,added_target_ids=sorted(frozen_ids-old_ids),
        original_outputs=original,
        only_code_change=dict(before='keep = new.genes_2step.gt(0)',after='keep = new.compound_id.isin(fixed tier==1 target IDs)'),
        unchanged='H7 rank-residual formulas, covariates, two-sided p, D4 200 permutations and seed, 10000 bootstraps and seed, output schema; no model refits')
    secondary.write(manifest_path,audit)
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(SCRIPT)+' [fixed tier1 scope correction]','exec'),namespace)
    namespace['h7']()
    result=pd.read_csv(secondary.OUT/'tables/h7_rice.csv')
    assert result.n.eq(54).all() and result.valid_permutations.eq(200).all()
    corrected=[]
    for relative in ['out/tables/h7_rice.csv','out/tables/h7_rice_D4_null.csv','out/secondary/h7_rice_checkpoint.json']:
        corrected.append(dict(path=relative,sha256=secondary.sha(secondary.ROOT/relative)))
    audit.update(status='PASS',completed_at=secondary.now(),corrected_outputs=corrected,
                 source_file_unchanged=secondary.sha(SCRIPT)==EXPECTED_SOURCE_SHA256)
    secondary.write(manifest_path,audit)
    print('H7 fixed tier1 scope corrected; original tables preserved in '+str(backup))

if __name__=='__main__':main()
