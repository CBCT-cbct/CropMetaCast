import os
import sys
import zipfile
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_article'))
import figstyle as fs
import figicons as fi

fs.style()
FIG = 1
B, S, T = fs.SIZES
OV = fs.sd(1, 'a_S1_dataset_overview')
S01 = fs.sd(1, 'b_S01_per_target_r')
S07 = fs.sd(1, 'c_S07_random_vs_relatedness')
S04 = fs.sd(1, 'd_S04_oof_examples')
S03 = fs.sd(1, 'e_S03_best_named_top4')
S99 = fs.sd(2, 'S99_heldout_all_tests_summary')

RELEASE_ZIP = os.environ.get('PLANTMPA_RELEASE_ZIP','')

def release_index():
    if not os.path.exists(RELEASE_ZIP):
        return fs.sd(14, 'model_index_v10')
    with zipfile.ZipFile(RELEASE_ZIP) as z:
        name = next(n for n in z.namelist() if n.endswith('registry/model_index.csv'))
        return pd.read_csv(z.open(name))


MI = release_index()

# ---------------------------------------------------------------- numbers for panel a, all derived from the tables
def _num(s):
    s = str(s).replace(',', '').strip()
    return int(s) if s.isdigit() else None


g_num = [v for v in (_num(x) for x in OV['G features']) if v is not None]
g_bins = OV.loc[OV['G features'].astype(str).str.contains('bins'), ['dataset', 'G features']]
t_txt = OV['T features (before filtering)'].astype(str)
t_has = t_txt.str.lower() != 'none'
t_num = [int(''.join(ch for ch in s.split()[0] if ch.isdigit())) for s in t_txt[t_has]]
N_POP = fs.rec(FIG, 'a', 'number of populations', int(OV['population'].nunique()), 'a_S1_dataset_overview', 'population', how='nunique')
N_DS = fs.rec(FIG, 'a', 'number of datasets', int(len(OV)), 'a_S1_dataset_overview', 'dataset', how='count')
G_MIN = fs.rec(FIG, 'a', 'fewest SNPs', min(g_num), 'a_S1_dataset_overview', 'G features', how='numeric_min')
G_MAX = fs.rec(FIG, 'a', 'most SNPs', max(g_num), 'a_S1_dataset_overview', 'G features', how='numeric_max')
G_BIN_DS = g_bins['dataset'].iloc[0]
G_BIN = fs.rec(FIG, 'a', f'recombination bins ({G_BIN_DS})', g_bins['G features'].iloc[0], 'a_S1_dataset_overview', 'G features',
               sel={'dataset': G_BIN_DS}, how='cell')
T_MIN = fs.rec(FIG, 'a', 'fewest expression features', min(t_num), 'a_S1_dataset_overview', 'T features (before filtering)', how='lead_numeric_min')
T_MAX = fs.rec(FIG, 'a', 'most expression features', max(t_num), 'a_S1_dataset_overview', 'T features (before filtering)', how='lead_numeric_max')
T_N = fs.rec(FIG, 'a', 'datasets with T', int(t_has.sum()), 'a_S1_dataset_overview', 'T features (before filtering)', how='count_not_none')
M_SUM = fs.rec(FIG, 'a', 'metabolite features', int(OV['metabolite features'].sum()), 'a_S1_dataset_overview', 'metabolite features', how='sum')
M_NAMED = fs.rec(FIG, 'a', 'named features', int(OV['named features'].sum()), 'a_S1_dataset_overview', 'named features', how='sum')
UNION_LINES = 3798   # FLAG: union of lines (manuscript); SourceData has no line lists; per-population maxima sum to 3,772
fs.rec(FIG, 'a', 'lines (union, not in source data)', UNION_LINES, 'a_S1_dataset_overview', 'lines', how='constant_flagged',
       note='kept on instruction; per-population maxima of the overview sum to 3,772; +21 CUBIC-leaf-only and +5 HZAU-grain-only lines '
            'give 3,798 (manuscript); line lists are not in the source data')
fs.flag(FIG, 'a', '3,798 lines', 'not derivable from SourceData (no line lists); kept as stated in the manuscript')
# held-out tests inside the training datasets (S99 tests whose name is a training dataset)
tr_tests = S99[S99.test.isin(OV.dataset.str.replace(' ', '_'))]
N_TRAIN_TESTS = fs.rec(FIG, 'a', 'training datasets with held-out lines', int(len(tr_tests)), 'S99_heldout_all_tests_summary', 'test',
                       sel={'test': list(tr_tests.test)}, how='count', wb='SourceData_Figure2.xlsx')
shares = 100 * tr_tests.n_heldout_lines / (tr_tests.n_heldout_lines + tr_tests.n_development_lines)   # 19.9-20.5 %
PCT = fs.rec(FIG, 'a', 'share of lines held out (%, median over tests, rounded)', int(round(float(np.median(shares)))),
             'S99_heldout_all_tests_summary', 'n_heldout_lines|n_development_lines', sel={'test': list(tr_tests.test)},
             how='heldout_pct', wb='SourceData_Figure2.xlsx')
fs.flag(FIG, 'a', '"7 datasets from 5 populations" (independent tests)',
        'counting rule not encoded in the source data (S13 lists 8 validation sets in 4 populations; sweet corn is elsewhere); '
        'drawn without numbers')
if MI is not None:
    N_CARDS = fs.rec(FIG, 'a', 'models in the release', int(len(MI)), 'registry/model_index.csv', 'model_id', how='count', wb='release')
    N_INT = fs.rec(FIG, 'a', 'models with 90% prediction intervals', int(MI.interval_q90.notna().sum()), 'registry/model_index.csv',
                   'interval_q90', how='notna_count', wb='release')
else:
    N_INT = None
    fs.flag(FIG, 'a', 'number of models with intervals', 'release package not reachable; number not drawn')

# ---------------------------------------------------------------- figure
H_MM = 170
fig = fs.newfig(H_MM)
TRAIN = fs.TRAIN
INK = '#2E2E2E'


def step(ax, x, y, n, title):
    ax.add_patch(Circle((x + 1.5, y), 1.45, fc='white', ec=INK, lw=1.0, zorder=6))
    ax.text(x + 1.5, y - 0.05, str(n), ha='center', va='center', fontsize=S, fontweight='bold', zorder=7)
    ax.text(x + 3.9, y, title, ha='left', va='center', fontsize=B, fontweight='bold', zorder=7)


def card(ax, x, y, w, h):
    fs.rbox(ax, x, y, w, h, fc=fs.BAND, ec='none', lw=0, r=1.6, z=0.5)


def short_ds(name):
    return {'CUBIC leaf': 'CUBIC', 'CUBIC kernel': 'CUBIC', 'AMP kernel': 'AMP', 'HZAU leaf': 'HZAU', 'HZAU grain': 'HZAU'}.get(name, name)


def panel_a(fig, top=1.0, H=76.0):
    ax = fs.canvas(fig, 0, top, 180, H)
    Y = lambda yy: H - yy               # y measured from the top of the panel

    # ---------- 1: crops, tissues and datasets (each plant in its own box, common baseline, equal drawn height)
    step(ax, 3.5, Y(2.8), 1, 'Crops, tissues and datasets')
    gy = Y(39.0)
    fi.soil(ax, 1.0, 66.0, gy, 3.6)
    plants = fi.plant_row(ax, 3.0, 64.5, gy, 30.0, gap_min=4.6)
    m, r, c = (p['anchors'] for p in plants)
    tis = [[], [], []]
    tis[0] += fi.tissue(ax, m['kernel'], 'kernel', fs.CROP['maize'], dx=-1.3, ha='right', ec=fs.CROP_EDGE['maize'])
    tis[0] += fi.tissue(ax, m['leaf'], 'leaf', fs.CROP['maize'], dx=1.3, ec=fs.CROP_EDGE['maize'])
    tis[1] += fi.tissue(ax, r['flag'], 'flag leaf', fs.CROP['rice'], dx=1.3, ec=fs.CROP_EDGE['rice'])
    tis[1] += fi.tissue(ax, r['grain'], 'grain', fs.CROP['rice'], dx=-1.3, ha='right', ec=fs.CROP_EDGE['rice'])
    tis[1] += fi.tissue(ax, r['leaf'], 'leaf', fs.CROP['rice'], dx=1.3, ec=fs.CROP_EDGE['rice'])
    tis[2] += fi.tissue(ax, c['shoot'], 'shoot', fs.CROP['canola'], dx=-1.3, ha='right', ec=fs.CROP_EDGE['canola'])
    tis[2] += fi.tissue(ax, c['leaf'], 'leaf', fs.CROP['canola'], dx=-1.3, ha='right', ec=fs.CROP_EDGE['canola'])
    # crop, species and datasets per tissue (from the overview sheet), under the soil band, one column per plant
    coltxt = [[], [], []]
    for p, crop, extra, shift in zip(plants, ('maize', 'rice', 'canola'), coltxt, (0.0, 1.6, 1.2)):
        x = p['bbox'][0] + shift
        sub = OV[OV.species.str.startswith(crop)]
        by_t = {}
        for _, rw in sub.iterrows():
            by_t.setdefault(rw.tissue, []).append(short_ds(rw.dataset))
        yy = Y(46.0)
        ax.add_patch(Rectangle((x, yy - 1.05), 2.1, 2.1, fc=fs.CROP[crop], ec=fs.CROP_EDGE[crop], lw=1.0, zorder=6))
        extra.append(ax.text(x + 2.9, yy, fs.CROP_LAB[crop], ha='left', va='center', fontsize=S, fontweight='bold', zorder=6))
        extra.append(ax.text(x + 2.9, yy - 2.75, fs.CROP_LATIN[crop], ha='left', va='center', fontsize=T, style='italic', zorder=6))
        for k, (tiss, dss) in enumerate(by_t.items()):
            uniq = list(dict.fromkeys(dss))
            extra.append(ax.text(x + 2.9, yy - 5.9 - 2.65 * k, f'{tiss}: ' + ', '.join(uniq), ha='left', va='center', fontsize=T, zorder=6))
    groups = [p['artists'] + extra for p, extra in zip(plants, tis)] + [None] + coltxt   # plants, then dataset columns
    # data scale, centred under block 1 (centre of the soil band), round 4
    xc1 = 1.0 + 66.0 / 2
    ax.text(xc1, Y(65.0), f'{N_POP} populations, {N_DS} datasets, {UNION_LINES:,} lines', ha='center', va='center', fontsize=S)
    ax.text(xc1, Y(68.0), 'genotypes (G) and metabolites (M) in all datasets', ha='center', va='center', fontsize=T)

    # ---------- 2: inputs and targets per line (mini data matrix); M has its own colour
    X2 = 70.0
    card(ax, X2 - 1.5, Y(41.5), 49.0, 40.5)
    step(ax, X2, Y(2.8), 2, 'Inputs and targets')
    cw, ch = 2.4, 2.4
    x0, ytop = X2 + 7.0, Y(10.8)
    g_shades = [fs.lch(95, 5, 285), fs.LAYER['G'], fs.LAYER_EDGE['G']]
    blocks = [('G', 6), ('T', 5), ('M', 3)]
    rng = np.random.RandomState(4)
    rows = ['1', '2', '3', '⋮', 'N']
    hdr = {'G': (fs.LAYER['G'], 'none'), 'T': (fs.LAYER['T'], 'none'), 'M': (fs.META, fs.META_EDGE)}
    xx = x0; spans = {}
    for name, ncol in blocks:
        hfc, hec = hdr[name]
        ax.add_patch(Rectangle((xx, ytop), ncol * cw, ch * 0.95, fc=hfc, ec=hec, lw=1.0, zorder=3))
        ax.text(xx + ncol * cw / 2, ytop + ch * 0.47, name, ha='center', va='center', fontsize=S, fontweight='bold', zorder=4)
        for i, rl in enumerate(rows):
            for j in range(ncol):
                yy = ytop - (i + 1) * ch
                if rl == '⋮':
                    continue
                if name == 'G':
                    fc = g_shades[rng.randint(3)]
                elif name == 'T':
                    a = 0.15 + 0.8 * rng.rand()
                    fc = mpl.colors.to_hex(np.array(mpl.colors.to_rgb('#FFFFFF')) * (1 - a) + np.array(mpl.colors.to_rgb(fs.LAYER_EDGE['T'])) * a)
                else:
                    fc = 'white'
                ax.add_patch(Rectangle((xx + j * cw, yy), cw, ch, fc=fc, ec='white', lw=1.0, zorder=3))
                if name == 'M':
                    v = 0.2 + 0.7 * rng.rand()
                    ax.add_patch(Rectangle((xx + j * cw + 0.35, yy + 0.5), (cw - 0.7) * v, ch - 1.0, fc=fs.META, ec='none', zorder=3.5))
        if name == 'M':
            ax.add_patch(Rectangle((xx, ytop - 5 * ch), ncol * cw, 5 * ch, fc='none', ec=fs.META_EDGE, lw=1.0, zorder=3.6))
        spans[name] = (xx, xx + ncol * cw)
        xx += ncol * cw + 1.2
    for i, rl in enumerate(rows):
        if rl == '⋮':
            for q in (-0.5, 0.0, 0.5):
                ax.add_patch(Circle((x0 - 1.9, ytop - (i + 0.5) * ch + q), 0.2, fc='black', ec='none', zorder=4))
                for nm_, (a_, b_) in spans.items():
                    dc = {'G': fs.LAYER_EDGE['G'], 'T': fs.LAYER_EDGE['T'], 'M': fs.META_EDGE}[nm_]
                    ax.add_patch(Circle(((a_ + b_) / 2, ytop - (i + 0.5) * ch + q), 0.2, fc=dc, ec='none', zorder=4))
            continue
        ax.text(x0 - 1.0, ytop - (i + 0.5) * ch, rl, ha='right', va='center', fontsize=T, zorder=4)
    ax.text(x0 - 5.4, ytop - 2.5 * ch, 'lines', ha='center', va='center', fontsize=T, rotation=90, zorder=4)
    ya = ytop + ch + 0.8
    ax.plot([spans['G'][0] + 0.5, spans['T'][1] - 0.5], [ya, ya], color='#4D4D4D', lw=1.0, zorder=4)
    for xg in (spans['G'][0] + 0.5, spans['T'][1] - 0.5):
        ax.plot([xg, xg], [ya, ya - 0.7], color='#4D4D4D', lw=1.0, zorder=4)
    fs.arrow(ax, (spans['G'][0] + spans['T'][1]) / 2, ya, (spans['M'][0] + spans['M'][1]) / 2, ya, lw=1.0, ms=5)
    ax.plot([(spans['M'][0] + spans['M'][1]) / 2] * 2, [ya, ytop + ch * 0.95], color='#4D4D4D', lw=1.0, zorder=4)
    ax.text((spans['G'][0] + spans['T'][1]) / 2, ya + 0.5, 'G, T or G+T predict each metabolite', ha='center', va='bottom', fontsize=T, zorder=4)
    ty0 = ytop - 5 * ch - 3.4
    lines = [('G', f'SNP genotypes: {G_MIN:,}–{G_MAX:,} SNPs', f'({G_BIN} in {G_BIN_DS})'),
             ('T', f'expression: {T_MIN:,}–{T_MAX:,} features', f'({T_N} datasets)'),
             ('M', f'metabolites: {M_SUM:,} features', f'({M_NAMED:,} with a compound name)')]
    for k, (nm, l1, l2) in enumerate(lines):
        yy = ty0 - k * 4.9
        fc = {'G': fs.LAYER['G'], 'T': fs.LAYER['T'], 'M': fs.META}[nm]
        ec = {'G': fs.LAYER_EDGE['G'], 'T': fs.LAYER_EDGE['T'], 'M': fs.META_EDGE}[nm]
        ax.add_patch(Rectangle((X2 + 0.4, yy - 1.15), 2.4, 2.4, fc=fc, ec=ec, lw=1.0, zorder=4))
        ax.text(X2 + 1.6, yy + 0.02, nm, ha='center', va='center', fontsize=T, fontweight='bold', zorder=5)
        ax.text(X2 + 4.0, yy + 0.05, l1, ha='left', va='center', fontsize=T, zorder=5)
        ax.text(X2 + 4.0, yy - 2.5, l2, ha='left', va='center', fontsize=T, zorder=5)

    # ---------- 3: models (grouped by functional form, from the code) and nested cross-validation
    X3 = 122.5
    card(ax, X3 - 1.5, Y(41.5), 59.0, 40.5)
    step(ax, X3, Y(2.8), 3, 'Models and cross-validation')
    yi = Y(8.6)
    for k, (grp, title, l1, l2) in enumerate((
            ('linear', 'Linear', 'ridge / GBLUP; elastic net (sparse)', None),
            ('nonlinear', 'Non-linear', 'kernel ridge (RBF), random forest, gradient', 'boosting, neural network; stack of all six'))):
        yk = yi - k * 4.2
        fs.rbox(ax, X3 + 0.2, yk - 1.3, 13.6, 2.6, fc=fs.GROUP[grp], ec=fs.GROUP_EDGE[grp], lw=1.0, r=0.8, z=3)
        ax.text(X3 + 7.0, yk, title, ha='center', va='center', fontsize=T, fontweight='bold', zorder=4)
        ax.text(X3 + 15.0, yk, l1, ha='left', va='center', fontsize=T, zorder=4)
        if l2:
            ax.text(X3 + 15.0, yk - 2.5, l2, ha='left', va='center', fontsize=T, zorder=4)
    cwg, chg = 3.1, 2.3
    clus = [fs.seq_cmap('violet')(v) for v in np.linspace(0.12, 0.95, 5)]
    rng2 = np.random.RandomState(11)
    mixed = rng2.permutation(np.repeat(np.arange(5), 4)).reshape(5, 4)
    gtop = Y(20.8)
    for g, (gx, title, sub, key) in enumerate(((X3 + 2.0, 'Random split', 'test lines drawn at random', 'random'),
                                               (X3 + 30.0, 'Relatedness-based split', 'test fold = a genetic cluster', 'relatedness'))):
        ax.text(gx + 2.5 * cwg + 1.6, gtop + 1.2, title, ha='center', va='bottom', fontsize=T, fontweight='bold')
        for i in range(5):
            ax.text(gx - 0.5, gtop - (i + 0.5) * chg, str(i + 1), ha='right', va='center', fontsize=T)
            for j in range(5):
                xx_, yy_ = gx + 1.6 + j * cwg, gtop - (i + 1) * chg
                fc = fs.SPLIT[key] if i == j else TRAIN
                ax.add_patch(Rectangle((xx_, yy_), cwg, chg, fc=fc, ec='white', lw=1.0, zorder=3))
                for q in range(4):
                    cl = mixed[j, q] if g == 0 else j
                    px = xx_ + cwg * (0.28 + 0.44 * (q % 2)); py = yy_ + chg * (0.30 + 0.40 * (q // 2))
                    ax.add_patch(Circle((px, py), 0.38, fc=clus[cl], ec='none', zorder=4))
        ax.text(gx + 2.5 * cwg + 1.6, gtop - 5 * chg - 0.9, sub, ha='center', va='top', fontsize=T)
    ax.text(X3 + 1.6, gtop + 1.2, 'fold', ha='right', va='bottom', fontsize=T)
    ky = Y(38.8)
    ax.add_patch(Rectangle((X3 + 0.8, ky - 0.9), 2.4, 1.8, fc=TRAIN, ec='none', zorder=4))
    ax.text(X3 + 3.7, ky, 'training', ha='left', va='center', fontsize=T)
    ax.add_patch(Rectangle((X3 + 13.0, ky - 0.9), 1.2, 1.8, fc=fs.SPLIT['random'], ec='none', zorder=4))
    ax.add_patch(Rectangle((X3 + 14.2, ky - 0.9), 1.2, 1.8, fc=fs.SPLIT['relatedness'], ec='none', zorder=4))
    ax.text(X3 + 16.2, ky, 'test', ha='left', va='center', fontsize=T)
    for k, s_ in enumerate(clus):
        ax.add_patch(Circle((X3 + 23.4 + k * 1.15, ky), 0.45, fc=s_, ec='none', zorder=4))
    ax.text(X3 + 29.6, ky, 'lines by genetic cluster', ha='left', va='center', fontsize=T)

    # ---------- 4: expectation
    X4 = 70.0
    card(ax, X4 - 1.5, Y(76.0), 50.3, 32.5)
    step(ax, X4, Y(46.6), 4, 'Expectation without training')
    ED_TXT = r'$E_D=\dfrac{h^2·Nh^2}{Nh^2+M_e}$'
    w_ed = fs.text_mm(ax, ED_TXT, B + 1.0)[0] + 2 * 5.0          # formula box fitted to the formula (round 4)
    fs.rbox(ax, X4 + 23.5 - w_ed / 2, Y(61.0), w_ed, 10.6, fc='white', ec=INK, lw=1.0, r=1.2, z=3)
    ax.text(X4 + 23.5, Y(55.7), ED_TXT, ha='center', va='center', fontsize=B + 1.0, zorder=4)
    for (sym, txt, xs, yy) in ((r'$h^2$', 'SNP heritability', X4 + 3.6, Y(64.2)), (r'$N$', 'number of lines', X4 + 28.0, Y(64.2)),
                               (r'$M_e$', 'effective number of chromosome segments', X4 + 3.6, Y(67.4))):
        ax.text(xs, yy, sym, ha='center', va='center', fontsize=S, zorder=4)
        ax.text(xs + 3.3, yy, txt, ha='left', va='center', fontsize=T, zorder=4)
    ax.text(X4 + 2.0, Y(72.1), 'expected R² of the linear G model', ha='left', va='center', fontsize=T)   # v1.3b (12-09): 'no parameter fitted to prediction accuracy' deleted (user)

    # ---------- 5: tests
    X5 = 122.5
    card(ax, X5 - 1.5, Y(76.0), 28.5, 32.5)
    step(ax, X5, Y(46.6), 5, 'Tests')
    for i in range(5):
        for j in range(4):
            ax.add_patch(Rectangle((X5 + 0.6 + j * 1.3, Y(52.6) - i * 1.3), 1.3, 1.3,
                                   fc=fs.SPLIT['random'] if i in (1, 3) else TRAIN, ec='white', lw=1.0, zorder=3))
    ax.text(X5 + 6.6, Y(51.4), 'held-out lines', ha='left', va='center', fontsize=T, fontweight='bold')
    ax.text(X5 + 6.6, Y(54.0), f'{N_TRAIN_TESTS} training datasets', ha='left', va='center', fontsize=T)
    ax.text(X5 + 6.6, Y(56.6), f'about {PCT}% of lines', ha='left', va='center', fontsize=T)
    fi.icon_scatter(ax, X5 + 0.6, Y(67.2), 5.0)
    ax.text(X5 + 6.6, Y(61.6), 'independent', ha='left', va='center', fontsize=T, fontweight='bold')
    ax.text(X5 + 6.6, Y(64.2), 'datasets not used', ha='left', va='center', fontsize=T)
    ax.text(X5 + 6.6, Y(66.8), 'for training', ha='left', va='center', fontsize=T)
    ax.text(X5 + 0.4, Y(70.8), 'expected vs observed', ha='left', va='center', fontsize=T)
    ax.text(X5 + 0.4, Y(73.4), 'accuracy in each test', ha='left', va='center', fontsize=T)

    # ---------- 6: outputs (model counts from the release registry: all models, and those with 90% intervals)
    X6 = 152.5
    card(ax, X6 - 1.5, Y(76.0), 29.0, 32.5)
    step(ax, X6, Y(46.6), 6, 'Outputs')
    fi.icon_tiles(ax, X6 + 0.4, Y(57.2), 5.6, 5.4, [fs.CROP['maize'], fs.CROP['rice'], fs.CROP['canola']])
    ax.text(X6 + 6.8, Y(51.6), 'PlantMPA', ha='left', va='center', fontsize=S, fontweight='bold')
    ax.text(X6 + 6.8, Y(54.2), 'accuracy atlas', ha='left', va='center', fontsize=T)
    ax.text(X6 + 6.8, Y(56.8), 'three crops', ha='left', va='center', fontsize=T)
    fi.icon_card(ax, X6 + 0.4, Y(68.4), 5.6, 5.8)
    ax.text(X6 + 6.8, Y(60.6), 'CropMetaCast', ha='left', va='center', fontsize=S, fontweight='bold')
    if N_INT is not None:
        ax.text(X6 + 6.8, Y(63.2), f'{N_CARDS:,} models;', ha='left', va='center', fontsize=T)
        ax.text(X6 + 6.8, Y(65.8), f'{N_INT:,} with 90%', ha='left', va='center', fontsize=T)
        ax.text(X6 + 6.8, Y(68.4), 'prediction', ha='left', va='center', fontsize=T)
        ax.text(X6 + 6.8, Y(71.0), 'intervals', ha='left', va='center', fontsize=T)

    for (xa, ya_, xb, yb) in ((66.6, 22.0, 68.3, 22.0), (118.6, 22.0, 120.6, 22.0), (94.0, 41.8, 94.0, 43.3),
                              (118.6, 60.0, 120.6, 60.0), (136.0, 41.8, 136.0, 43.3), (149.1, 60.0, 150.6, 60.0)):
        fs.arrow(ax, xa, Y(ya_), xb, Y(yb), lw=1.0, ms=6)
    return ax, groups, plants


axA, PLANT_GROUPS, PLANTS = panel_a(fig)
fs.letter(fig, 0.0, 0.6, 'a')

# =====================================================================================  b: per-metabolite r (violins)
crops = [('maize', ['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel']), ('rice', ['Rice210', 'HZAU_leaf', 'HZAU_grain']),
         ('canola', ['IPK', 'Canola_RIPR'])]
YB = 85.0
axb = fs.A(fig, 15.0, YB, 117.0, 29.0)
pos, xt, xl = {}, [], []
cur = 0.0; groups_b = {}
for crop, dss in crops:
    start = cur
    for ds in dss:
        lays = [l for l in ['G', 'T', 'GT'] if ((S01.dataset == ds) & (S01.layer == l)).any()]
        for k, l in enumerate(lays):
            pos[(ds, l)] = cur + k
        xt.append(cur + (len(lays) - 1) / 2); xl.append(fs.DS_LAB[ds].replace(' ', '\n'))
        cur += len(lays) + 0.7
    groups_b[crop] = (start - 0.5, cur - 0.7 - 0.5)
    cur += 0.6
for (ds, l), p in pos.items():
    sel = {'dataset': ds, 'layer': l}
    v = fs.select(S01, sel).r.dropna().values
    kde = gaussian_kde(v, bw_method=0.25 if len(v) > 40 else 0.45)
    ys = np.linspace(v.min() - 0.02, v.max() + 0.02, 200); dens = kde(ys); dens = dens / dens.max() * 0.42
    axb.fill_betweenx(ys, p - dens, p + dens, fc=fs.LAYER[l], lw=0, zorder=2)
    axb.plot(np.r_[p - dens, (p + dens)[::-1], p - dens[0]], np.r_[ys, ys[::-1], ys[0]], color=fs.LAYER_EDGE[l], lw=1.0, zorder=2.5)
    fs.rec(FIG, 'b', f'{ds} {l}: n', len(v), 'b_S01_per_target_r', 'r', sel=sel, how='count')
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    fs.rec(FIG, 'b', f'{ds} {l}: q25', q1, 'b_S01_per_target_r', 'r', sel=sel, how='q25')
    fs.rec(FIG, 'b', f'{ds} {l}: median', med, 'b_S01_per_target_r', 'r', sel=sel, how='median')
    fs.rec(FIG, 'b', f'{ds} {l}: q75', q3, 'b_S01_per_target_r', 'r', sel=sel, how='q75')
    axb.plot([p, p], [q1, q3], color=fs.LAYER_EDGE[l], lw=1.8, zorder=5, solid_capstyle='butt')
    axb.scatter([p], [med], s=16, color='white', ec=fs.LAYER_EDGE[l], lw=1.0, zorder=6)
axb.axhline(0, color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=0)
axb.set_xticks(xt); axb.set_xticklabels(xl)
axb.tick_params(axis='x', length=0, pad=3)
axb.set_ylabel('Prediction accuracy\n(Pearson r per metabolite)')
axb.set_ylim(-0.4, 1.0); axb.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0]); axb.set_xlim(-0.8, cur - 0.6)
for crop, (x0, x1) in groups_b.items():
    fs.band(axb, x0, x1, fs.CROP_LAB[crop], fs.CROP_TINT[crop], y=1.025, h=0.085)
    axb.plot([x0, x1], [1.025, 1.025], transform=axb.get_xaxis_transform(), color=fs.CROP[crop], lw=1.4, clip_on=False, zorder=3,
             solid_capstyle='butt')
fs.box_legend(axb, [(fs.LAYER_LAB[l], fs.LAYER[l], fs.LAYER_EDGE[l]) for l in ['G', 'T', 'GT']],
              loc='upper left', ncol=3, bbox=(0.005, 1.0), handlelength=1.4, handleheight=0.8, columnspacing=1.0)
fs.letter(fig, 0.0, YB - 6.5, 'b')

# =====================================================================================  c: random vs relatedness-based split
axc = fs.A(fig, 151.5, YB + 1.0, 27.0, 27.0)
cats = [('CUBIC leaf (maize)', 'CUBIC leaf\n(linear G)', 'maize'), ('Rice210', 'Rice210', 'rice'), ('HZAU_leaf', 'HZAU leaf', 'rice'),
        ('HZAU_grain', 'HZAU grain', 'rice'), ('IPK (canola)', 'IPK', 'canola'), ('RIPR leaf (canola)', 'RIPR', 'canola')]
for k, (dsn, lab, c_) in enumerate(cats):
    yk = len(cats) - 1 - k
    a = fs.rec(FIG, 'c', f'{lab.splitlines()[0]}: random median r', fs.select(S07, {'dataset': dsn, 'split': 'random'}).median_r.iloc[0],
               'c_S07_random_vs_relatedness', 'median_r', sel={'dataset': dsn, 'split': 'random'})
    b_ = fs.rec(FIG, 'c', f'{lab.splitlines()[0]}: relatedness median r', fs.select(S07, {'dataset': dsn, 'split': 'relatedness'}).median_r.iloc[0],
                'c_S07_random_vs_relatedness', 'median_r', sel={'dataset': dsn, 'split': 'relatedness'})
    axc.plot([b_, a], [yk, yk], color=fs.CROP_EDGE[c_], lw=1.2, zorder=1, solid_capstyle='butt')
    axc.scatter([a], [yk], s=fs.MS['summary'], color=fs.SPLIT['random'], ec=fs.SPLIT_EDGE['random'], lw=1.0, zorder=3)
    axc.scatter([b_], [yk], s=fs.MS['summary'], color=fs.SPLIT['relatedness'], ec=fs.SPLIT_EDGE['relatedness'], lw=1.0, zorder=3)
    axc.add_patch(Rectangle((-0.06, yk - 0.32), 0.035, 0.64, transform=axc.get_yaxis_transform(), fc=fs.CROP[c_],
                            ec=fs.CROP_EDGE[c_], lw=1.0, clip_on=False, zorder=2))
axc.set_yticks(range(len(cats))); axc.set_yticklabels([c[1] for c in cats][::-1])
axc.tick_params(axis='y', pad=6)
axc.set_ylim(-0.6, len(cats) - 0.4); axc.set_xlim(0, 0.65); axc.set_xticks([0, 0.2, 0.4, 0.6])
axc.set_xlabel('Median r')
fs.tidy(axc, 'x')
hs = [plt.Line2D([], [], marker='o', ls='', mfc=fs.SPLIT[k], mec=fs.SPLIT_EDGE[k], mew=1.0, ms=5.2, label=lab)
      for k, lab in (('random', 'random split'), ('relatedness', 'relatedness-based'))]
axc.legend(handles=hs, loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=1, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.2)
fs.letter(fig, 135.5, YB - 6.5, 'c')

# =====================================================================================  d: observed vs out-of-fold predicted
YD = 128.0
exs = [('Rice210', 'Tricin O-malonylhexoside', 'rice', 'Rice210, G+T'), ('CUBIC_leaf', 'GABA', 'maize', 'CUBIC leaf, G+T')]
for k, (ds, nm, crop, ttl) in enumerate(exs):
    ax = fs.A(fig, 14.0 + k * 33.0, YD, 24.0, 24.0)
    sel = {'dataset': ds, 'name': nm}
    g = fs.select(S04, sel).dropna(subset=['predicted', 'observed'])
    xp = fs.rec(FIG, 'd', f'{nm}: predicted', g.predicted.values, 'd_S04_oof_examples', 'predicted', sel=sel, how='array')
    yo = fs.rec(FIG, 'd', f'{nm}: observed', g.observed.values, 'd_S04_oof_examples', 'observed', sel=sel, how='array')
    ax.scatter(xp, yo, s=fs.MS['dense'], color=fs.CROP_EDGE[crop], alpha=0.6, lw=0, rasterized=True, zorder=3)
    lo, hi = min(xp.min(), yo.min()), max(xp.max(), yo.max())
    ax.plot([lo, hi], [lo, hi], color=fs.REF, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(0.97, 0.03, 'dashed: 1:1', transform=ax.transAxes, ha='right', va='bottom', fontsize=T)
    rr = np.corrcoef(xp, yo)[0, 1]
    txt = 'r = ' + fs.fmt_num(rr, '.2f')
    fs.rec(FIG, 'd', f'{nm}: r label', rr, 'd_S04_oof_examples', 'predicted|observed', sel=sel, how='pearson', text=txt, fmt='.2f')
    ax.set_title(nm + '\n' + ttl, fontsize=T, loc='left', pad=2)
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, ha='left', va='top', fontsize=T)
    ax.set_xlabel('Prediction (log2)')
    if k == 0:
        ax.set_ylabel('Observed (log2)')
    ax.margins(0.05)
fs.letter(fig, 0.0, YD - 7.5, 'd')

# =====================================================================================  e: three best named metabolites
S3 = S03[S03['rank'] <= 3].copy(); S3['ds'] = S3.dataset.replace({'IPK_canola': 'IPK', 'RIPR_leaf': 'Canola_RIPR'})


def short(s_):
    s_ = ' '.join(s_.replace('(absolute oil)', '').split()); return s_ if len(s_) <= 44 else s_[:43] + '…'


YE = 123.0; RH = 2.5
cols = [(['CUBIC_leaf', 'CUBIC_kernel', 'WiDiv', 'AMP_kernel'], 100.5, 22.0), (['Rice210', 'IPK', 'Canola_RIPR'], 154.0, 31.0)]
for k, (dss, x0, lw_mm) in enumerate(cols):
    nrows = 4 * len(dss)
    ax = fs.A(fig, x0, YE, 21.0, RH * nrows)
    yy = 0; ydat = []; ytick = []; heads = []
    for ds in dss:
        g = S3[S3.ds == ds].sort_values('rank'); heads.append((yy, fs.DS_LAB[ds], fs.DS_CROP[ds])); yy -= 1
        for _, r_ in g.iterrows():
            sel = {'dataset': r_.dataset, 'rank': int(r_['rank'])}
            val = fs.rec(FIG, 'e', f'{fs.DS_LAB[ds]} rank {int(r_["rank"])}: r', r_.r, 'e_S03_best_named_top4', 'r', sel=sel)
            fs.rec(FIG, 'e', f'{fs.DS_LAB[ds]} rank {int(r_["rank"])}: name', r_.metabolite, 'e_S03_best_named_top4', 'metabolite', sel=sel,
                   text=short(r_.metabolite))
            ydat.append((yy, val, fs.DS_CROP[ds])); ytick.append((yy, short(r_.metabolite))); yy -= 1
    for y_, r_, c_ in ydat:
        ax.plot([0, r_], [y_, y_], color=fs.CROP_EDGE[c_], lw=1.0, zorder=1)
        ax.scatter([r_], [y_], s=fs.MS['point'], color=fs.CROP[c_], ec=fs.CROP_EDGE[c_], lw=1.0, zorder=3)
    ax.set_yticks([t[0] for t in ytick]); ax.set_yticklabels([t[1] for t in ytick])
    for y_, lab, c_ in heads:
        bx0 = -lw_mm / 21.0
        ax.add_patch(Rectangle((bx0, y_ - 0.44), 1.0 - bx0, 0.88, fc=fs.CROP_TINT[c_], lw=0, zorder=0, clip_on=False,
                               transform=ax.get_yaxis_transform()))
        ax.add_patch(Rectangle((bx0, y_ - 0.44), 0.035, 0.88, fc=fs.CROP[c_], lw=0, zorder=0.5, clip_on=False,
                               transform=ax.get_yaxis_transform()))
        ax.text(bx0 + 0.06, y_, lab, ha='left', va='center', fontsize=S, fontweight='bold', zorder=4, transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0]); ax.set_ylim(-(nrows - 0.5), 0.5)
    ax.set_xlabel('Prediction accuracy (r)')
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    fs.tidy(ax, 'x')
fs.letter(fig, 78.5, YE - 3.5, 'e')


def plant_gaps():
    """bounding boxes (mm) of the three plant groups incl. tissue labels and dataset columns, and the smallest gap"""
    i = PLANT_GROUPS.index(None)
    pb = fi.group_boxes_mm(axA, PLANT_GROUPS[:i]); cb = fi.group_boxes_mm(axA, PLANT_GROUPS[i + 1:])
    return pb, cb, fi.min_gap_mm(pb), fi.min_gap_mm(cb)


if __name__ == '__main__':
    fs.apply_line_floor(fig, fs.LINE_FLOOR)
    fs.check_fig(fig, 'Figure1')
    pb, cb, gp, gc = plant_gaps()
    print('plant boxes (mm):', [tuple(round(v, 1) for v in b) for b in pb], 'min gap plants', round(gp, 2),
          'min gap dataset columns', round(gc, 2), 'drawn height', round(PLANTS[0]['drawn_height'], 1))
    os.environ['FIG_PNG_DPI'] = '300'
    fs.save(fig, 'Figure1', outdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'))
