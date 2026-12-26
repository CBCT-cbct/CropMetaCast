"""Locked input loaders and design preparation; run on node003 only."""
from atlas_common import *
import csv
import gzip
import io
import re
import zipfile
from collections import Counter

NEW_DATASETS=('Canola_RIPR','AMP_kernel')
INPUT=ROOT/'inputs'

def canonical(s):return re.sub(r'[\s_-]','',str(s).upper())

def save_dataset(ds,ids,names,Y,X,genes,G,K,kind,seed,boot_seed,extra):
    folder=OUT/'setup'/ds;folder.mkdir(parents=True,exist_ok=True)
    groups,_=rc.ward_clusters(K,n_pcs=10,ks=(25,50))
    parts={scheme:rc.make_partitions(len(ids),seed,groups=None if scheme=='random' else groups[25],n_outer=5,n_inner=3) for scheme in ('random','genetic')}
    targets=[f'M{i+1:05d}' for i in range(len(names))]
    for name,array in dict(Y=Y,X=X,G=G,K=K).items():np.save(folder/f'{name}.npy',array)
    write(folder/'design.json',dict(partitions=parts,bootstrap_groups=groups[50],partition_seed=seed,bootstrap_seed=boot_seed))
    write(folder/'metadata.json',dict(name=ds,n=len(ids),ids=list(ids),compounds=list(names),targets=targets,source_columns=list(range(len(names))),has_T=True,gene_names=list(genes),x_kind=kind,**extra))
    write(folder/'genotype_rows.json',dict(file=str(folder/'G.npy'),rows=list(range(len(ids)))))
    write(folder/'pathway_sets.json',{t:[] for t in targets})
    return dict(dataset=ds,n=len(ids),genes=len(genes),markers=G.shape[1],traits=len(names),partition_seed=seed,bootstrap_seed=boot_seed)

def canola():
    M=pd.read_csv(INPUT/'canola_leaf_raw.csv',index_col=0)
    ids=sorted(M.index)
    with zipfile.ZipFile(INPUT/'RIPR_gem_rpkm.zip') as z:
        with z.open('rpkm.txt') as f:
            header=f.readline().decode('utf-8-sig').rstrip('\r\n').split('\t')
            eids=header[1:] if header[0]=='' else header
            ix=np.asarray([eids.index(i) for i in ids])
            genes=[];values=[]
            for row in f:
                fields=row.decode().rstrip('\r\n').split('\t')
                if len(fields)<2:continue
                genes.append(fields[0]);values.append(np.asarray(fields[1:],np.float32)[ix])
    X=np.log2(np.asarray(values,np.float32).T+1);del values
    with zipfile.ZipFile(INPUT/'RIPR_snp.zip') as z:
        with z.open('snp.txt') as f:
            header=f.readline().decode('utf-8-sig').rstrip('\r\n').split('\t')
            gids=header[1:] if header[0]=='' else header
            ix=np.asarray([gids.index(i) for i in ids])
            bases={'A':{'A'},'C':{'C'},'G':{'G'},'T':{'T'},'R':{'A','G'},'Y':{'C','T'},'S':{'C','G'},'W':{'A','T'},'K':{'G','T'},'M':{'A','C'}}
            marker_ids=[];values=[];excluded=Counter();nrows=0
            for row in f:
                fields=row.decode().rstrip('\r\n').split('\t')
                if len(fields)<2:continue
                marker,*calls=fields;ref=marker.rsplit(':',1)[-1];assert ref in 'ACGT' and len(calls)==383
                nrows+=1;observed=set(calls);nonref=set();bad=False
                for call in observed:
                    if call not in bases:continue
                    nonref |= bases[call]-{ref}
                    if len(bases[call])==2 and ref not in bases[call]:bad=True
                if len(nonref)>1 or bad:
                    excluded['union']+=1;excluded['multi_nonref']+=len(nonref)>1;excluded['two_base_no_ref']+=bad
                    continue
                lookup={call:(0. if bs=={ref} else 1. if len(bs)==2 else 2.) for call,bs in bases.items() if len(bs-{ref})<=1 and (len(bs)==1 or ref in bs)}
                values.append(np.asarray([lookup.get(calls[i],np.nan) for i in ix],np.float32));marker_ids.append(marker)
    G=np.asarray(values,np.float32).T;del values
    assert nrows==355536 and excluded['multi_nonref']==1581 and excluded['two_base_no_ref']==352 and G.shape==(288,353955)
    np.save(OUT/'setup/canola_marker_ids.npy',np.asarray(marker_ids,str))
    # Full analysis genotype-only design GRM; per-fit G uses TrainingGRM unchanged.
    full,_=rc.grm(G)
    result=save_dataset('Canola_RIPR',ids,list(M.columns),M.loc[ids].to_numpy(float),X,genes,G,full,'canola_log2_rpkm',20261109,20261209,dict(stage_note='leaf',G_T_caveat='G and T are derived from the same leaf mRNA-seq reads; expressed-gene variants only; measurements not independent.',M_scale='native author per-line mean micromol/g',pathway_status='not testable: no validated local Brassica/Arabidopsis pathway gene-ID resource',training_GRM=True))
    result.update(D_SNP2_excluded=dict(excluded),source_marker_rows=nrows)
    return result

def amp():
    z=np.load(INPUT/'amp507_on_AMPshared_grid.npz',allow_pickle=False)
    gids=list(map(str,z['ids']));G0=z['G']
    tfile=INPUT/'GSE110315_5DAP_genes_fpkm-from-norm-counts.txt.gz'
    with gzip.open(tfile,'rt') as f:columns=f.readline().rstrip('\r\n').split('\t')[1:]
    T=pd.read_csv(tfile,sep='\t',index_col=0,dtype={c:np.float32 for c in columns})
    oil=pd.read_csv(INPUT/'amp_oil_AA_raw.csv');lc=pd.read_csv(INPUT/'amp_lcms_raw.csv')
    oil.index=oil['*stock_name'].map(canonical);lc.index=lc['*stock_name'].map(canonical)
    maps={s:{canonical(v):i for i,v in enumerate(ids) if sum(canonical(w)==canonical(v) for w in ids)==1} for s,ids in [('G',gids),('T',list(T.columns))]}
    ids=sorted(set(maps['G'])&set(maps['T']))
    rows=np.asarray([maps['G'][i] for i in ids]);G=np.asarray(G0[rows],np.float32)
    K=np.load(INPUT/'K_amp_shared.npy')[np.ix_(rows,rows)]
    X=T.iloc[:,[maps['T'][i] for i in ids]].to_numpy(np.float32).T.copy();genes=list(map(str,T.index))
    eligibility=pd.read_csv(INPUT/'amp_trait_eligibility.csv')
    e2missing=set(read(INPUT/'amp_missing_e2_ids.json'))
    cols=[c for c in lc if re.fullmatch(r'#.+_E[123]',str(c))]
    corrected={};corrected_raw={};qc=[]
    for col in cols:
        v=pd.to_numeric(lc[col],errors='coerce').astype(float);v=v.where(np.isfinite(v))
        if col.endswith('_E2'):v.loc[lc.index.isin(e2missing)]=np.nan
        assert not (v.dropna()<0).any(),'Unexpected negative outside fixed T4b correction: '+col
        positive=v[v>0];assert len(positive),'No positive minimum: '+col
        replacement=float(positive.min()/2);nzero=int((v==0).sum());v=v.mask(v==0,replacement)
        corrected_raw[col]=v.copy()
        logged=np.log2(v);center=float(logged.mean());corrected[col]=logged-center
        qc.append(dict(column=col,n_finite=int(v.notna().sum()),zeros_replaced=nzero,replacement=replacement,center=center))
    corrected=pd.DataFrame(corrected,index=lc.index);corrected_raw=pd.DataFrame(corrected_raw,index=lc.index)
    all_y=[];names=[];trait_records=[];raw_log_means=[]
    for row in eligibility.itertuples():
        if not row.included:continue
        if row.source=='P012_LCMS':
            selected=row.environment_columns.split(';');v=corrected[selected].mean(axis=1)
            raw_for_property=corrected_raw[selected].mean(axis=1)
            name=row.trait.replace('_',' ')
        else:
            v=pd.to_numeric(oil[row.trait],errors='coerce').astype(float).where(lambda x:np.isfinite(x))
            raw_for_property=v.copy()
            # Same task-4 scalar transform rule, fixed by source code before values read.
            from scipy.stats import skew
            finite=v.dropna().to_numpy();do_log=bool(np.all(finite>0) and skew(finite,bias=True)>1)
            if do_log:v=np.log2(v)
            name=row.display_name
        aligned=v.reindex(ids).to_numpy(float);assert int(np.isfinite(aligned).sum())==row.n_G_T_M
        mean_raw=float(raw_for_property.reindex(ids).mean())
        raw_log_means.append(float(np.log2(mean_raw)) if mean_raw>0 else np.nan)
        all_y.append(aligned);names.append(name);trait_records.append(dict(source=row.source,source_trait=row.trait,compound=name,n_observed=int(np.isfinite(aligned).sum())))
    Y=np.asarray(all_y).T
    result=save_dataset('AMP_kernel',ids,names,Y,X,genes,G,K,'amp_fpkm',20261110,20261210,dict(stage_note='different-stage T: 5-DAP kernel expression; mature kernel M',G_T_caveat='',M_scale='task4/T4b fixed scalar and environment aggregation rules',pathway_status='not testable for affected compounds: required task4 gene-ID crosswalk absent',training_GRM=False))
    np.save(OUT/'setup/AMP_kernel/raw_log_mean_abundance.npy',np.asarray(raw_log_means,float))
    pd.DataFrame(qc).to_csv(OUT/'audit/amp_T4b_QC.csv',index=False)
    pd.DataFrame(trait_records).to_csv(OUT/'tables/new_trait_sources.csv',index=False)
    return result

def main():
    assert read(OUT/'freeze_record.json')['status']=='FROZEN'
    for folder in ('setup','tables','audit'): (OUT/folder).mkdir(exist_ok=True)
    records=[]
    for ds,fn in [('Canola_RIPR',canola),('AMP_kernel',amp)]:
        checkpoint=OUT/f'audit/prepared_{ds}.json'
        if not checkpoint.exists():write(checkpoint,fn())
        records.append(read(checkpoint))
    write(OUT/'setup/h3_eligibility.json',{ds:{} for ds in NEW_DATASETS})
    write(OUT/'audit/data_preparation_atlas_ext.json',dict(at=now(),datasets=records,prediction_fits=0))
    print(json.dumps(dict(stage='datasets_prepared',datasets=records)))

if __name__=='__main__':main()
