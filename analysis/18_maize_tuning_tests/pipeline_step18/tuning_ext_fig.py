"""Source-backed step18 figures, generated only with evaluation authorization."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tuning_ext_stats import require_authorization


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def make_figures(primary, contributions, selections, output, *, authorization=None):
    require_authorization(authorization)
    from tuning_ext_common import safe_path
    output = safe_path(output)
    import os
    output.mkdir(parents=True,exist_ok=True)
    # Matplotlib's first font-cache write must remain inside the authorized output.
    os.environ['MPLCONFIGDIR'] = str(output / '.matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Microsoft YaHei','SimHei'],
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    artifacts = []
    classes = [c for c in ('LS','LO','KS','KF','KA') if any(r['class']==c for r in contributions)]
    modules = sorted({r['module'] for r in contributions})
    for field in ('unique','standalone'):
        matrix = np.full((len(classes),len(modules)),np.nan)
        for i,cls in enumerate(classes):
            for j,module in enumerate(modules):
                values = [float(r[field]) for r in contributions if r['class']==cls and r['module']==module]
                if values: matrix[i,j]=np.mean(values)
        limit = max(.02,float(np.nanmax(np.abs(matrix)))) if np.isfinite(matrix).any() else .02
        fig,ax = plt.subplots(figsize=(max(8,.8*len(modules)),4.5),constrained_layout=True)
        color = ax.imshow(np.ma.masked_invalid(matrix),cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(len(modules)),modules,rotation=45,ha='right')
        ax.set_yticks(range(len(classes)),classes)
        for i in range(len(classes)):
            for j in range(len(modules)):
                if np.isfinite(matrix[i,j]): ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',fontsize=8)
        ax.set_title(field.capitalize()+' module contribution: descriptive mean across targets and schemes')
        fig.colorbar(color,ax=ax,label='Mean paired delta R2; no aggregate significance test')
        path=output/('module_'+field+'.png')
        fig.savefig(path,dpi=200)
        plt.close(fig)
        artifacts.append(str(path))
    path=output/'primary_forest.pdf'
    with PdfPages(path) as pdf:
        for test_type in ('P1','P2','P3','P4','P5'):
            rows=[r for r in primary if r['test_type']==test_type]
            for start in range(0,len(rows),32):
                page=rows[start:start+32]
                fig,ax=plt.subplots(figsize=(11,max(4,.26*len(page)+1.6)),constrained_layout=True)
                for i,row in enumerate(page):
                    center,lo,hi=[float(row[k]) for k in ('dR2','dR2_lo','dR2_hi')]
                    color='#146b40' if row['verdict_tuning']=='improved' else ('#a93232' if row['verdict_tuning']=='worse' else '#586477')
                    ax.plot([lo,hi],[i,i],color=color,lw=1.4)
                    ax.plot(center,i,'o',color=color,ms=3.5)
                labels=[' | '.join(str(r.get(k,'')) for k in ('target','scheme','module')) for r in page]
                ax.set_yticks(range(len(page)),labels,fontsize=7)
                ax.invert_yaxis()
                ax.axvline(0,color='#333333',lw=.8)
                ax.axvline(.02,color='#999999',ls=':',lw=.8)
                ax.axvline(-.02,color='#999999',ls=':',lw=.8)
                ax.set_xlabel('Paired delta R2 with Ward-50 bootstrap 95% interval')
                ax.set_title(test_type+' primary contrasts; color follows step12 rule')
                pdf.savefig(fig)
                plt.close(fig)
    artifacts.append(str(path))
    forward=[r for r in selections if r.get('arm')=='A_cv' and r.get('method','nnls')=='nnls']
    if forward:
        cells=sorted({r['cell'] for r in forward})
        selected_modules=set()
        for row in forward:
            value=row['modules']
            if isinstance(value,str): value=json.loads(value)
            selected_modules.update(value)
        names=sorted(selected_modules)
        matrix=np.zeros((len(cells),len(names)))
        for i,cell in enumerate(cells):
            records=[r for r in forward if r['cell']==cell]
            if len(records)!=7: raise ValueError('A_cv frequency requires exactly seven folds')
            for j,module in enumerate(names):
                matrix[i,j]=sum(module in (json.loads(r['modules']) if isinstance(r['modules'],str) else r['modules']) for r in records)/7
        if names:
            fig,ax=plt.subplots(figsize=(max(7,len(names)),max(5,.28*len(cells))),constrained_layout=True)
            color=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=1,aspect='auto')
            ax.set_xticks(range(len(names)),names,rotation=45,ha='right')
            ax.set_yticks(range(len(cells)),cells,fontsize=7)
            ax.set_title('A_cv forward module selection frequency across seven outer folds')
            fig.colorbar(color,ax=ax,label='Selected folds / 7')
            path=output/'acv_selection.png'
            fig.savefig(path,dpi=200)
            plt.close(fig)
            artifacts.append(str(path))
    return artifacts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths',required=True)
    parser.add_argument('--authorization',required=True)
    args=parser.parse_args()
    import os
    os.environ['R18_PATHS']=args.paths
    from tuning_ext_common import load_paths,require_stage,atomic_json
    from tuning_ext_stats import authorization_from_file
    paths=load_paths(args.paths)
    auth=authorization_from_file(args.authorization)
    if auth.kind=='unblinded': require_stage('C8',paths)
    elif auth.kind=='permuted': require_stage('B',paths)
    root=Path(paths['OUT18'])/{'synthetic':'synthetic','permuted':'dryrun','unblinded':''}[auth.kind]
    selections=read_rows(root/'stats/acv_selection.csv')
    artifacts=make_figures(read_rows(root/'stats/contrasts_primary.csv'),read_rows(root/'stats/module_contributions.csv'),
                           selections,root/'figures',authorization=auth)
    atomic_json(root/'figures/manifest.json',dict(figures=artifacts,authorization_kind=auth.kind))


if __name__=='__main__':
    main()
