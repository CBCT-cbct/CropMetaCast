"""Descriptive published-candidate benchmark; run only after the primary family."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'out'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def gene_scores(Y):
    from rice_bio_gs2 import mapping,abs_pearson
    md=read(OUT/'setup/Rice210/metadata.json')
    genes,cols,all_map,_,_=mapping(md);genes=genes.rename(columns={'chromosome':'chr'})
    X=np.load(OUT/'setup/Rice210/X.npy',mmap_mode='r')[:,cols]
    Y=np.asarray(Y,float)
    if np.isfinite(Y).all():R=abs_pearson(X,Y)
    else:
        R=np.column_stack([abs_pearson(X[np.isfinite(y)],y[np.isfinite(y),None])[:,0] for y in Y.T])
    score=np.asarray(all_map@R)
    return genes,score
def benchmark(cand,genes,score,md,tissue):
    # Highest-LOD leaf or seed pair within each published candidate gene.
    cand=cand[cand.trait.str.endswith('-L' if tissue=='leaf' else '-S')].copy()
    cand=cand.sort_values('lod',ascending=False,kind='stable').drop_duplicates('msu')
    gidx={g:i for i,g in enumerate(genes.rap)};tidx={t:i for i,t in enumerate(md['compounds'])}
    qtl=pd.read_csv(OUT/f'reference/gong_csv/Gong2013_PNAS_sd02_Dataset2_sheet{2 if tissue=="leaf" else 3}.csv',skiprows=3)
    rng=np.random.Generator(np.random.PCG64(20261126));units=[];nulls=[]
    for _,c in cand.iterrows():
        row={'tissue':tissue,'msu':c.msu,'rap':c.rap if pd.notna(c.rap) else '', 'trait':c.trait,'lod':float(c.lod),'chr':int(c.chr),'inf_mb':float(c.inf_mb),'sup_mb':float(c.sup_mb),'status':'not evaluable'}
        if c.rap not in gidx or c.trait not in tidx:
            row['reason']='No coordinate-mapped array gene or target';units.append(row);continue
        gi=gidx[c.rap];ti=tidx[c.trait];lo=float(c.inf_mb)*1e6;hi=float(c.sup_mb)*1e6
        mid=(lo+hi)/2;gmid=(genes.start.to_numpy()+genes.end.to_numpy())/2
        interval=np.flatnonzero((genes.chr.to_numpy()==int(c.chr))&(gmid>=lo)&(gmid<=hi))
        row['interval_gene_count']=len(interval)
        row['candidate_midpoint_inside']=bool(gi in interval)
        row['candidate_overlap_inside']=bool(genes.iloc[gi].chr==int(c.chr) and genes.iloc[gi].end>=lo and genes.iloc[gi].start<=hi)
        match=qtl[(qtl.metabolite==c.trait)&(qtl.Chr==int(c.chr))&(qtl['inf.Mb']*1e6<=mid)&(qtl['sup.Mb']*1e6>=mid)]
        row['peak_source']='S2 highest-LOD containing midpoint' if len(match) else 'S5 midpoint fallback'
        peak=float(match.sort_values('LOD',ascending=False,kind='stable').iloc[0]['Peak.Mb'])*1e6 if len(match) else mid
        row['peak_mb']=peak/1e6
        row['genome_percentile']=float((rankdata(score[:,ti],method='average')[gi]-.5)/len(genes))
        if len(interval)<5 or gi not in interval:
            row['reason']='Fewer than 5 interval genes' if len(interval)<5 else 'Candidate midpoint outside its published interval';units.append(row);continue
        ranks=(rankdata(score[interval,ti],method='average')-.5)/len(interval)
        local=int(np.flatnonzero(interval==gi)[0]);row['interval_percentile']=float(ranks[local]);row['rank_first']=bool(score[gi,ti]==np.max(score[interval,ti]))
        dist=np.abs(gmid[interval]-peak);cdist=abs(gmid[gi]-peak)
        controls=np.argsort(np.abs(dist-cdist),kind='stable')[:10]
        draws=rng.choice(controls,size=10000,replace=True);nulls.append(ranks[draws])
        row['control_gene_count']=len(controls);row['status']='evaluable';row['reason']='';units.append(row)
    good=[r for r in units if r['status']=='evaluable']
    summary={'tissue':tissue,'candidate_units':len(units),'evaluable_units':len(good),'not_evaluable_units':len(units)-len(good),'descriptive_only':True,'bootstrap_or_draw_seed':20261126,'control_draws':10000}
    if good:
        observed=float(np.mean([r['interval_percentile'] for r in good]));null=np.mean(nulls,axis=0)
        summary.update(mean_interval_percentile=observed,descriptive_p=float((1+np.count_nonzero(null>=observed))/10001),fraction_rank_first=float(np.mean([r['rank_first'] for r in good])),mean_genome_percentile=float(np.mean([r['genome_percentile'] for r in good])),control_null_quantiles=np.quantile(null,[.025,.5,.975]).tolist())
        np.save(OUT/f'checkpoints/gs1_{tissue}_distance_null.npy',null)
    return units,summary
def main():
    assert (OUT/'tables/primary_family.csv').exists(),'Primary family must be written first'
    (OUT/'checkpoints').mkdir(exist_ok=True)
    cand=pd.read_csv(ROOT/'inputs/sd05_candidate_genes.csv');allunits=[];summaries={}
    for tissue,folder in [('leaf','Rice210'),('seed','Rice210_seed')]:
        md=read(OUT/f'setup/{folder}/metadata.json');genes,scores=gene_scores(np.load(OUT/f'setup/{folder}/Y.npy'))
        units,summary=benchmark(cand,genes,scores,md,tissue);allunits+=units;summaries[tissue]=summary
    msu_path=Path('data/cubic/external/rice210_resources/msu7_all.locus_brief_info.7.0')
    msu=pd.read_csv(msu_path,sep='\t')
    msu=msu[msu.is_representative.eq('Y')].drop_duplicates('locus').set_index('locus')
    for row in allunits:
        row['msu7_coordinate_status']='available' if row['msu'] in msu.index else 'unavailable'
        if row['msu'] not in msu.index:continue
        coord=msu.loc[row['msu']];chrom=int(str(coord.chr).replace('Chr',''));start=int(coord.start);stop=int(coord.stop)
        lo=row['inf_mb']*1e6;hi=row['sup_mb']*1e6
        row.update(msu7_chr=chrom,msu7_start=start,msu7_end=stop,msu7_midpoint_inside=bool(chrom==row['chr'] and lo<=(start+stop)/2<=hi),msu7_overlap_inside=bool(chrom==row['chr'] and stop>=lo and start<=hi))
    pd.DataFrame(allunits).to_csv(OUT/'tables/gs1_units.csv',index=False)
    summaries['MSU7_coordinate_source']={'path':str(msu_path),'sha256':hashlib.sha256(msu_path.read_bytes()).hexdigest(),'rule':'representative MSU7 transcript; original S5 interval in Mb'}
    summaries['interpretation']='Published mQTL and candidates use the same 210 lines; not independent validation. A null benchmark cannot refute protein-sequence-mediated candidates.'
    summaries['conventions']=['Highest LOD chosen separately within leaf and seed pairs, ties retain locked input order.','Gene midpoint determines interval membership; overlap additionally audited. Outside-interval candidates are not evaluable for within-interval ranking.','Use the 10 interval genes nearest in absolute distance-to-peak difference, including the candidate; if interval has 5-9 genes use all.','If multiple S2 rows contain the S5 midpoint, use highest LOD, stable source-order ties.','Seed missing labels, if any, use pairwise-complete Pearson with the same probe-to-gene aggregation.']
    write(OUT/'tables/gs1_summary.json',summaries)
    audit='''# Gong 2013 nomination audit

Status: not evaluable for the requested methods audit. Europe PMC metadata for PMC3864304 (PMID 24259710) was retrieved, but its HTML/PDF endpoints returned HTTP 403 and its fullTextXML endpoint returned HTTP 500. Network use was restricted to Europe PMC. The cached metadata describes data mining as the nomination approach; it does not establish whether expression data entered nomination. No conclusion about expression-data independence is made.

Source: [Europe PMC article](https://europepmc.org/articles/PMC3864304). Request records and metadata are preserved in out/reference/gong_europepmc_*.json. This secondary limitation does not alter either primary analysis.
'''
    (OUT/'tables/gs1_nomination_audit.md').write_text(audit,encoding='utf-8')
    print(json.dumps({'status':'complete','GS1':summaries},ensure_ascii=True))
if __name__=='__main__':main()
