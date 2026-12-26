"""Internal reports and figures, every numerical statement read from saved result files."""
from atlas_common import *
import csv


def fmt(x):
    return 'NA' if pd.isna(x) else f'{x:.4g}'


def table(frame):
    heads = list(frame.columns)
    rows = ['| '+' | '.join(heads)+' |','| '+' | '.join(['---']*len(heads))+' |']
    for _,r in frame.iterrows():
        rows.append('| '+' | '.join(fmt(x) if isinstance(x,(float,np.floating)) else str(x) for x in r)+' |')
    return '\n'.join(rows)


def evidence(verdicts,stop=False):
    template = ROOT.parents[1]/'queue_20261105/ref/evidence_matrix_v2_v28.csv'
    with template.open(encoding='utf-8-sig',newline='') as f: cols = next(csv.reader(f))
    protocol = read(OUT/'protocol_atlas.json') if (OUT/'protocol_atlas.json').exists() else {}
    rows = []
    definitions = protocol.get('hypotheses_unchanged')
    if definitions is None: definitions = read(OUT/'audit/definition_audit.json')['hypotheses_unchanged']
    for text in definitions:
        if isinstance(text,dict): text = text['text']
        h = text.split(' ')[1]
        related = [r for r in verdicts if str(r['hypothesis']).startswith(h)]
        row = {c:'' for c in cols}
        row.update({'ID':'R24-'+h,'Question':text.lstrip('- '),'Input needed for new sample':'G / T / M (depending on hypothesis)',
                    'Implication for paper wording (updated)':('STOP: not evaluated' if stop else '; '.join(r['hypothesis']+': '+r['verdict'] for r in related))+'; '+NOTICE,
                    'Source files':'out/tables/hypotheses.csv; out/tables/hypotheses_overall.csv; out/gates/R24_null.json; out/protocol_atlas.json'})
        rows.append(row)
    with (OUT/'evidence_rows_atlas.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)


def stop_report(gate):
    intro = [NOTICE,'','Status: STOP','',gate['reason'],'']
    zh,en = intro.copy(),intro.copy()
    rows=[]
    for h in ['H1','H2','H3','H4','H5','H6','H7']:
        zh += [f'{h}: Not evaluated. Gate did not pass, real hypothesis test was not run; biological hypothesis validity cannot be determined from this.','']
        en += [f'{h}: not evaluated. The mandatory gate prevented real hypothesis testing; no biological verdict is inferred.','']
        rows.append(dict(hypothesis=h,status='NOT_EVALUATED',p=None,p_holm=None,reason=gate['reason']))
    zh += ['Atlas-computed predictions and pre-lock properties are saved in local tables. Gate details and issues are in gates/R24_stop.json.','',
           'Errata and deviations: see deviations.json. The locked protocol was not modified.']
    en += ['Stored atlas predictions and pre-freeze properties remain available locally. Gate details and the lead analyst question are in gates/R24_stop.json.','',
           'Errata/deviations: see deviations.json. The frozen protocol was not modified.']
    pd.DataFrame(rows).to_csv(OUT/'tables/hypotheses.csv',index=False)
    (OUT/'results_summary_atlas.md').write_text('\n'.join(zh)+'\n',encoding='utf-8')
    (OUT/'summary_en.md').write_text('\n'.join(en)+'\n',encoding='utf-8')
    evidence([],True)


def report():
    assert read(OUT/'gates/R24_null.json')['status']=='PASS'
    H = pd.read_csv(OUT/'tables/hypotheses.csv')
    V = pd.read_csv(OUT/'tables/hypotheses_overall.csv')
    A = pd.read_csv(OUT/'tables/predictability_all.csv')
    P = pd.read_csv(OUT/'setup/properties_P1_P5.csv')
    N = read(OUT/'gates/R24_null.json')
    C = read(OUT/'audit/final_mapping_coverage.json')
    deviations = read(OUT/'deviations.json')
    zh = [NOTICE,'','Status: PASS. The study is internally pre-specified; original hypotheses and lead analyst decisions are saved verbatim in protocol_atlas. Properties and mappings were computed and locked before real predictions; real hypothesis tests were run only after the null test passed.','']
    en = [NOTICE,'','Status: PASS. This analysis was pre-specified. Original hypotheses and the lead analyst decision are preserved verbatim in protocol_atlas. Properties and mappings were computed and frozen before predictions; real hypothesis tests followed the mandatory null gate.','']
    for h in ['H1','H2','H3','H4','H5','H6','H7']:
        vs = V[V.hypothesis.str.startswith(h)]
        details = []
        for v in vs.itertuples():
            r = H[(H.hypothesis==v.hypothesis)&(H.dataset==v.primary_dataset)].iloc[0]
            s = f'{v.hypothesis}: {v.verdict}; primary={v.primary_dataset}; n={int(r.n)}'
            if bool(r.testable):
                s += f'; effect={fmt(r.statistic)}'
                if r.hypothesis=='H3':
                    s += f'; successes={int(r.successes)}; one-sided CP upper={fmt(r.cp_upper_95)}; Holm p={fmt(r.p_holm)}; median pathway-minus-random-median={fmt(r.effect_median)} [{fmt(r.effect_lo)}, {fmt(r.effect_hi)}]'
                else:
                    s += f'; bootstrap CI=[{fmt(r.ci_lo)}, {fmt(r.ci_hi)}]'
                    if r.hypothesis!='H4': s += f'; '+('nominal p=' if r.hypothesis=='H1' else 'Holm p=')+fmt(r.p if r.hypothesis=='H1' else r.p_holm)
                if pd.notna(v.same_sign_other_datasets): s += f'; same-sign other datasets={int(v.same_sign_other_datasets)}/{int(v.testable_other_datasets)}'
            details.append(s)
        zh += [f'{h}: '+ '; '.join(details)+'. All per-dataset verdicts and untestable cases are listed in tables/hypotheses.csv.','']
        en += [h+': '+'. '.join(details)+'. All dataset-level results and untestable hypotheses are retained in tables/hypotheses.csv.','']
    atlas = []
    for ds,frame in A[A.partition=='random'].groupby('dataset',sort=False):
        row = dict(dataset=ds,compounds=len(frame),median_R2_G=frame.R2_G.median(),median_R2_T=frame.R2_T.median(),median_R2_GT=frame.R2_GT.median())
        atlas.append(row)
    atlas = pd.DataFrame(atlas)
    atlas.to_csv(OUT/'tables/atlas_summary.csv',index=False)
    zh += ['Atlas summary (random split; full results for genetic split are in predictability_all.csv):','',table(pd.read_csv(OUT/'tables/atlas_summary.csv')),'',
           f"Pathway mapping covers {C['mapped_compounds']}/{C['total_compounds']} compounds in the dataset; ClassyFire successfully classified {C['classyfire_classified']}, with {C['classyfire_na']} missing. Missing annotations were not filled in using predicted results.",'']
    en += ['Atlas summary (random partition; full genetic-partition results are in predictability_all.csv):','',table(pd.read_csv(OUT/'tables/atlas_summary.csv')),'',
           f"Pathway mapping covers {C['mapped_compounds']}/{C['total_compounds']} dataset-specific compounds; ClassyFire classified {C['classyfire_classified']}, with {C['classyfire_na']} NA. Missing annotations were not resolved using prediction results.",'']
    ng = pd.DataFrame([dict(dataset=d,any_Holm_fraction=v['fraction'],passed=v['passed'],H3_calibration_p=N['h3_calibration'][d].get('upper_tail_p',np.nan)) for d,v in N['datasets'].items()])
    ng.to_csv(OUT/'tables/null_gate_summary.csv',index=False)
    zh += ['Gate results: citation file integrity, model adapter, property lock, prediction coverage, and the required null test all passed.','',table(pd.read_csv(OUT/'tables/null_gate_summary.csv')),'',
           'Interpretation limits: rice uses the flag-leaf panel locked by the citation loader; compound identities are unresolved, so pathway properties are NA. The technical-variance hypothesis can only be tested in CUBIC; the original cross-dataset support threshold is retained, and the verdict cannot be relaxed due to insufficient testable datasets. The max-locus metric is the within-training-set GLS single-marker explained share, an association metric; the normalized correlation coefficient is unstable when heritability is near zero. The association between pathway gene count and RNA activity does not demonstrate causation.','',
           'ClassyFire is a descriptive supplement; hypothesis testing still uses the locked original chemical classification. References: [Brzozowski et al. paper](https://pubmed.ncbi.nlm.nih.gov/35470586/); [GNPS ClassyFire API documentation](https://ccms-ucsd.github.io/GNPSDocumentation/api/#structure-classyfire).','']
    en += ['Gates passed: inherited source integrity, model adapters, pre-prediction property freeze, prediction coverage, and mandatory null checks.','',table(pd.read_csv(OUT/'tables/null_gate_summary.csv')),'',
           'Limits: Rice uses the cited fixed flag-leaf panel; unresolved compound identities make pathway properties NA. Technical variance is testable only in CUBIC, and the original replication threshold is retained. The largest-locus measure is the training-set GLS single-marker explained share, an association measure. Normalized correlation becomes unstable near zero heritability. Pathway/RNA associations do not establish causality.','',
           'ClassyFire is descriptive; hypotheses retain the original fixed classes. References: [Brzozowski et al.](https://pubmed.ncbi.nlm.nih.gov/35470586/), [GNPS ClassyFire API](https://ccms-ucsd.github.io/GNPSDocumentation/api/#structure-classyfire).','']
    zh += [f"Errata: {len(deviations.get('errata',[]))} items; scientific protocol deviations: {len(deviations.get('analysis_deviations',[]))} items. Engineering fixes and pre-lock detail choices are in deviations.json and protocol_atlas.json.",'',
           'Outputs: protocol_atlas.md/json, freeze_record.json, tables/, figures/, evidence_rows_atlas.csv, gates/, status.json. Open questions: none.']
    en += [f"Errata: {len(deviations.get('errata',[]))}; scientific protocol deviations: {len(deviations.get('analysis_deviations',[]))}. Engineering repairs and pre-freeze operational choices are documented in deviations.json and protocol_atlas.json.",'',
           'Outputs: protocol_atlas.md/json, freeze_record.json, tables/, figures/, evidence_rows_atlas.csv, gates/, and status.json. Open lead analyst questions: none.']
    (OUT/'results_summary_atlas.md').write_text('\n'.join(zh)+'\n',encoding='utf-8')
    (OUT/'summary_en.md').write_text('\n'.join(en)+'\n',encoding='utf-8')
    evidence(V.to_dict('records'))


def figures():
    assert read(OUT/'gates/R24_null.json')['status']=='PASS'
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    A = pd.read_csv(OUT/'tables/predictability_all.csv')
    P = pd.read_csv(OUT/'setup/properties_P1_P5.csv')
    I = pd.read_csv(OUT/'tables/properties_infold.csv')
    H = pd.read_csv(OUT/'tables/hypotheses.csv')
    D = A[A.partition=='random'].merge(P,on=['dataset','compound_id','compound'],validate='one_to_one').merge(I[I.partition=='random'][['dataset','compound_id','largest_locus_share']],on=['dataset','compound_id'],validate='one_to_one')
    def save(fig,name):
        fig.text(.01,.005,'Internal use where the unpublished dataset appears. Canola G/T: same leaf mRNA-seq reads. AMP: different-stage T (5-DAP vs mature kernel).',fontsize=6)
        fig.tight_layout(rect=(0,.025,1,1))
        fig.savefig(OUT/'figures'/f'{name}.png',dpi=180)
        fig.savefig(OUT/'figures'/f'{name}.pdf')
        plt.close(fig)
    both = A.merge(P[['dataset','compound_id','chemical_class']],on=['dataset','compound_id'],validate='many_to_one')
    for ds,fds in both.groupby('dataset',sort=False):
        fig,axes = plt.subplots(2,2,figsize=(12,8))
        for i,partition in enumerate(['random','genetic']):
            f = fds[fds.partition==partition]
            for ax,arm in zip(axes[i],['G','T']):
                cats = sorted(f.loc[f['R2_'+arm].notna(),'chemical_class'].unique())
                if cats: ax.boxplot([f.loc[f.chemical_class==c,'R2_'+arm].dropna() for c in cats],vert=False,tick_labels=cats)
                else: ax.text(.5,.5,'Not applicable',ha='center',transform=ax.transAxes)
                ax.axvline(0,color='grey',lw=.6);ax.set_xlabel('Pooled outer R², '+arm);ax.set_title(partition)
        fig.suptitle(ds);save(fig,'predictability_by_class_'+ds)
    fig,axes = plt.subplots(1,2,figsize=(11,5))
    for ax,partition in zip(axes,['random','genetic']):
        for ds,f in A[A.partition==partition].groupby('dataset',sort=False): ax.scatter(f.R2_G,f.R2_T,s=10,alpha=.55,label=ds)
        ax.set(xlabel='G pooled outer R²',ylabel='T pooled outer R²',title=partition);ax.legend(fontsize=7)
    save(fig,'T_against_G')
    pairs = {'H1':('h2_snp','R2_G'),'H5':('largest_locus_share','r_G_over_sqrt_h2'),
             'H6':('run_day_variance_share','R2_G')}
    for h in ['H1','H2','H3','H4','H5','H6','H7']:
        fig,ax = plt.subplots(figsize=(7,5))
        if h in pairs:
            x,y = pairs[h]
            for ds,f in D.groupby('dataset',sort=False):
                mask = f[x].notna()&f[y].notna()
                if mask.any(): ax.scatter(f.loc[mask,x],f.loc[mask,y],s=10,alpha=.6,label=ds)
            ax.set(xlabel=x,ylabel=y)
            if h=='H5': ax.set_yscale('symlog',linthresh=1)
            if h=='H6':
                for ds,f in D[D.dataset.str.startswith('CUBIC')].groupby('dataset'):
                    if f.R2_T.notna().any(): ax.scatter(f.run_day_variance_share,f.R2_T,s=13,marker='x',label=ds+' T')
            if h=='H7': ax.set_title('Raw relationship shown; H7 tests adjust for h² and class')
            ax.legend(fontsize=7)
        elif h=='H7':
            f = H[H.hypothesis.isin(['H7a','H7b'])&H.testable]
            for i,r in enumerate(f.itertuples()):
                ax.plot([r.ci_lo,r.ci_hi],[i,i],color='steelblue');ax.scatter(r.statistic,i,color='steelblue')
            ax.set_yticks(range(len(f)),f.hypothesis+' '+f.dataset)
            ax.axvline(0,color='grey',ls='--')
            ax.set_xlabel('Partial Spearman correlation, adjusted for h² and class')
        elif h=='H2':
            groups,labels_ = [],[]
            for ds,f in D[D.R2_T.notna()].groupby('dataset',sort=False):
                for central in (True,False):
                    g = f[f.central_carbon==central]
                    if len(g): groups.append(g.R2_T-g.R2_G);labels_.append(ds+(' central' if central else ' other'))
            ax.boxplot(groups,vert=False,tick_labels=labels_);ax.set_xlabel('R²_T − R²_G')
        else:
            f = H[(H.hypothesis==h)&H.testable].copy()
            for i,r in enumerate(f.itertuples()):
                if h=='H3':
                    ax.plot([i,i],[r.statistic,r.cp_upper_95],color='steelblue');ax.scatter(i,r.statistic,color='steelblue')
                else:
                    ax.plot([i,i],[r.ci_lo,r.ci_hi],color='steelblue');ax.scatter(i,r.statistic,color='steelblue')
            ax.set_xticks(range(len(f)),f.dataset,rotation=25)
            ax.axhline(.05 if h=='H3' else .5,color='grey',ls='--')
            ax.set_ylabel('Pathway success fraction; one-sided CP upper' if h=='H3' else 'Median PC10/T ratio; bootstrap interval')
        fig.suptitle(h);save(fig,h)
    write(OUT/'gates/R24_reports.json',dict(status='PASS',completed_at=now(),figures=len(list((OUT/'figures').glob('*.png'))),
          report_sha256={n:sha(OUT/n) for n in ['summary_en.md','results_summary_atlas.md','evidence_rows_atlas.csv']}))


if __name__=='__main__': report();figures()
