"""P1/P2 and P3 bindings for the two specified public input formats, on node003."""
from atlas_common import *
from atlas_models import Genetics
from atlas_vendor import classify,norm,CLASSES,TCA
from atlas_ext_compound_mapping import map_compound
import re

def main():
    assert read(OUT/'freeze_record.json')['status']=='FROZEN'
    results=[];classes=[];mappings=[]
    for ds in NEW_DATASETS:
        D=load(ds);g=Genetics(D)
        for j,target in enumerate(D['targets']):
            p=OUT/f'setup/property_checkpoints/{ds}/{target}.json'
            if p.exists():row=read(p)
            else:
                y=np.asarray(D['Y'][:,j],float);finite=np.isfinite(y);rows=np.flatnonzero(finite)
                eig,K=g.eigen(rows);fit=eig.fit(y[finite],np.ones((len(rows),1)))
                h2=rc.h2_from_fit(fit,K[np.ix_(rows,rows)])
                if ds=='Canola_RIPR':logmean=float(np.log2(np.mean(y[finite]))) if np.mean(y[finite])>0 else None
                else:logmean=float(np.load(OUT/'setup/AMP_kernel/raw_log_mean_abundance.npy')[j])
                name=D['compounds'][j];classification_name=re.sub(r'^(Hydrolysed )| \((oil percentage|absolute oil)\)$','',name)
                cls=classify(classification_name)
                central=cls==CLASSES[0] or re.sub('[^a-z0-9]','',norm(classification_name)) in TCA
                row=dict(dataset=ds,compound_id=target,compound=name,h2_snp=h2,h2_log_delta=fit['log_delta'],h2_at_grid_edge=fit['edge'],h2_n_observed=int(finite.sum()),missing_fraction=1-float(finite.mean()),log_mean_abundance=logmean,run_day_variance_share=None,chemical_class=cls,central_carbon=central,genes_1step=None,genes_2step=None,log_genes_1step=None,log_genes_2step=None,number_reactions=None,metabolism=None,central_carbon_distance=None,pathway_median_log_expression=None,pathway_median_cv=None,pathway_expressed_fraction=None,expressed_pathway_genes=None,pathway_status=D['pathway_status'],classyfire_superclass=None,classyfire_class=None,classyfire_status='NA_no_validated_local_identity_taxonomy',G_T_caveat=D['G_T_caveat'],stage_note=D['stage_note'])
                row.update(map_compound(classification_name))
                write(p,row)
            results.append(row)
            classes.append({k:row[k] for k in ('dataset','compound_id','compound','chemical_class','central_carbon','classyfire_superclass','classyfire_class','classyfire_status')})
            mappings.append(dict(dataset=ds,compound_id=target,compound=row['compound'],corncyc_compound_ids=row.get('corncyc_compound_ids',''),status=row.get('status',D['pathway_status']),note='Compound identity/taxonomy reused locally; no manual gene/ortholog mapping; H3/H7 unavailable as specified.',genes_1step='',genes_2step='',expression_columns=''))
        progress('properties_'+ds,properties_completed=len(results))
    old=pd.read_csv(ROOT/'legacy/setup/properties_P1_P5.csv')
    new=pd.DataFrame(results)
    pd.concat([old,new],ignore_index=True).to_csv(OUT/'setup/properties_P1_P5.csv',index=False)
    for name,frame in [('class_mapping.csv',pd.DataFrame(classes)),('compound_pathway_mapping.csv',pd.DataFrame(mappings))]:
        pd.concat([pd.read_csv(ROOT/'legacy/tables'/name),frame],ignore_index=True).to_csv(OUT/'tables'/name,index=False)
    write(OUT/'gates/R24b_properties.json',dict(status='PASS',at=now(),new_properties=len(new),prediction_fits=0))
    print(json.dumps(dict(stage='properties_complete',new_compounds=len(new))))

if __name__=='__main__':main()
