"""Locked-model adapters, training-only GWAS and pathway/random-set ridge workers."""
from atlas_common import *
from atlas_feature_adapters import feature_state, feature_values, labels
from collections import OrderedDict, Counter
from scipy.linalg import eigh
import gc

TAU_KERNEL = 0.6772802784188465  # unchanged mlp_core.TAU


def verify_freeze():
    f = read(OUT / 'freeze_record.json')
    for path, expected in f['scripts'].items():
        if sha(ROOT / path) != expected: raise RuntimeError('Locked script mismatch: '+path)
    assert f['status'] == 'FROZEN'
    return f


def feature_fit(D, a):
    if D['name'] == 'CUBIC_leaf':
        tr = r4.cc.FeatureTransform('T').fit(D['X'][a])
        return dict(mean=tr.mean, scale=tr.scale, keep=tr.keep)
    return feature_state(D['X'][a], D['x_kind'])


def part_for(D, scheme, fold):
    p = D['parts'][scheme][fold]
    tr, te = p['train'], p['test']
    if D['name'] == 'CUBIC_kernel' and scheme == 'genetic':
        tr = tr[D['K'][np.ix_(tr, te)].max(axis=1) <= TAU_KERNEL]
    return dict(p, train=tr, evaluation_training_rows=p['train'])


def feature_matrix(D, rows, st, cols):
    x = feature_values(D, rows, cols)
    mu, sd = st['mean'][cols], st['scale'][cols]
    return (np.where(np.isfinite(x), x, mu)-mu)/sd


class FastRidge:
    """Algebraically identical centered/trace-normalized KRR; primal when fewer columns."""
    def __init__(self, Xa, Xb, mask):
        self.N = len(Xa)
        mean = Xa.mean(0)
        a, b = Xa-mean, Xb-mean
        energy = np.mean(np.sum(a*a, axis=1))
        if not energy > 1e-12: raise ValueError('Degenerate feature energy')
        a, b = a/np.sqrt(energy), b/np.sqrt(energy)
        a = a[mask]
        m = a.mean(0)
        a, b = a-m, b-m
        if a.shape[1] < a.shape[0]:
            v, U = eigh(a.T@a, check_finite=False)
            self.project = U.T@a.T
            self.cross = b@U
        else:
            v, U = eigh(a@a.T, check_finite=False)
            self.project = U.T
            self.cross = (b@a.T)@U
        self.v = np.maximum(v, 0)

    def path(self, y, fracs):
        mean = float(np.mean(y))
        proj = self.project@(y-mean)
        return (mean+self.cross@(proj[:, None]/(self.v[:, None]+self.N*np.asarray(fracs)[None, :]))).T


class KernelRidge:
    def __init__(self, k, c, mask):
        kr = rc.KRR(k, c, mask)
        self.project, self.cross = kr.vectors.T, kr.ev@kr.vectors
        self.v, self.N = kr.values, kr.N
    def path(self, y, fracs):
        mean = float(np.mean(y))
        proj = self.project@(y-mean)
        return (mean+self.cross@(proj[:, None]/(self.v[:, None]+self.N*np.asarray(fracs)[None, :]))).T


def tune_predict(D, levels, lf, factory, want_oof=False):
    cubic = D['name'] == 'CUBIC_leaf'
    grid = np.asarray(r4.FINE_ALPHAS) if cubic else rl.WIDE
    items, loss, count = [], np.zeros(len(grid)), 0
    for li, (a, b) in enumerate(levels[:-1]):
        ya, yb = lf(a, b)
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        if ma.sum() < 3 or not mb.any(): raise ValueError('Insufficient observed labels in locked inner split')
        krr = factory(li, ma)
        P = krr.path(ya[ma], grid)
        scale = float(np.std(ya[ma])) if cubic else 1.
        loss += np.sum(((P[:, mb]-yb[mb])/scale)**2, axis=1)
        count += int(mb.sum())
        items.append((P, b))
    if cubic:
        j = int(np.argmin(loss))
        f, info = float(grid[j]), dict(fraction=float(grid[j]), inner_mse=float(loss[j]/count), grid_size=len(grid), n_extensions=0)
    else:
        def inner(fr):
            jj = [int(np.argmin(np.abs(np.log10(grid)-np.log10(v)))) for v in fr]
            assert np.allclose(np.log10(grid[jj]), np.log10(fr), atol=1e-10)
            return loss[jj], count
        f, info = rc.tune_fraction(inner)
        j = int(np.argmin(np.abs(np.log10(grid)-np.log10(f))))
    a, b = levels[-1]
    ya, yb = lf(a, b)
    ma = np.isfinite(ya)
    pred = factory(len(levels)-1, ma).path(ya[ma], [f])[0]
    result = dict(pred=pred, ytr=ya, yev=yb, info=info)
    if want_oof:
        index = {int(row):i for i,row in enumerate(a)}
        oof = np.full(len(a), np.nan)
        for P, rows in items: oof[[index[int(r)] for r in rows]] = P[j]
        result['oof'] = oof
    return result


def genotype_source(D):
    if 'G' in D: return D['G'], np.arange(D['n'])
    record = read(OUT / f"setup/{D['name']}/genotype_rows.json")
    return np.load(input_path(record['file'], OUT / 'setup' / D['name']), mmap_mode='r'), np.asarray(record['rows'], int)


class Genetics:
    def __init__(self, D):
        self.D, self.cache = D, OrderedDict()
        self.raw, self.grows = genotype_source(D)
        self.train_grm = None
        if D['name'] in ('UNPUB', 'Canola_RIPR'):
            # D-SNP3 requires training-only canola marker QC and GRM fitting;
            # reuse the unchanged locked training-only GRM adapter and its standard-GRM algebra.
            raw = self.raw if np.array_equal(self.grows, np.arange(len(self.raw))) else self.raw[self.grows]
            self.train_grm = TrainingGRM(raw, max_cache=12)
    def eigen(self, rows):
        key = np.asarray(rows, np.int64).tobytes()
        if self.train_grm is not None:
            eig = self.train_grm.reml(rows)
            return eig, self.train_grm.active
        if key not in self.cache:
            if len(self.cache) >= 12: self.cache.popitem(last=False)
            self.cache[key] = rc.REMLX(self.D['K'][np.ix_(rows, rows)])
        return self.cache[key], self.D['K']
    def fit(self, rows, y, ev):
        eig, K = self.eigen(rows)
        fit = eig.fit(y, np.ones((len(rows), 1)))
        p = fit['beta'][0]+K[np.ix_(ev, rows)]@fit['alpha']
        return p, fit, eig
    def largest_share(self, rows, y, fit, eig, unit):
        # Reuses unchanged mlp/prior_gblup.emmax_scan rotated-intercept algebra.
        folder = OUT / 'tmp/gwas' / unit
        folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(np.asarray(rows, '<i8').tobytes()).hexdigest()
        path = folder / (key+'.npy')
        n, m = len(rows), self.raw.shape[1]
        if not path.exists():
            zr = np.lib.format.open_memmap(path.with_suffix('.partial.npy'), mode='w+', dtype='float64', shape=(n, m))
            for start in range(0, m, 1024):
                end = min(m, start+1024)
                x = np.asarray(self.raw[np.ix_(self.grows[rows], np.arange(start,end))], float)
                count = np.isfinite(x).sum(0)
                mean = np.divide(np.nansum(x,0), count, out=np.zeros(end-start), where=count>0)
                freq = mean/2
                keep = (count/n>=.9)&(np.minimum(freq,1-freq)>=.05)
                x = np.where(np.isfinite(x), x, mean)
                sd = x.std(0)
                keep &= sd>1e-12
                x = (x-mean)/np.where(sd>1e-12,sd,1)
                x[:,~keep] = 0
                zr[:,start:end] = eig.U.T@x
            zr.flush()
            del zr
            path.with_suffix('.partial.npy').replace(path)
        zr = np.load(path, mmap_mode='r')
        w = 1/(eig.d+10.**fit['log_delta'])
        yt, it = eig.U.T@y, eig.U.T@np.ones(n)
        ii = float(np.sum(w*it*it))
        yi = float(np.sum(w*yt*it))
        yy = float(np.sum(w*yt*yt)-yi*yi/ii)
        best = 0.
        for start in range(0, m, 1024):
            z = np.asarray(zr[:,start:start+1024])
            zi, zy = z.T@(w*it), z.T@(w*yt)
            zz = np.einsum('ij,i,ij->j', z,w,z)-zi*zi/ii
            zy = zy-zi*yi/ii
            share = np.divide(zy*zy, zz*yy, out=np.zeros_like(zz), where=zz>1e-12)
            best = max(best,float(np.max(share)))
        assert -1e-8 <= best <= 1+1e-7
        return float(np.clip(best,0,1))


def run_base(ds, scheme, fold):
    verify_freeze()
    dest = OUT / f'results/base/{ds}_{scheme}_{fold}.npz'
    if dest.exists(): return
    dest.parent.mkdir(parents=True, exist_ok=True)
    D = load(ds)
    p = part_for(D, scheme, fold)
    tr, te = p['train'], p['test']
    levels = p['inner']+[(tr,te)] if D['has_T'] else [(tr,te)]
    G = Genetics(D)
    kernels, cache = {}, OrderedDict()
    if D['has_T']:
        for li, (a,b) in enumerate(levels):
            st = feature_fit(D,a)
            cols = np.flatnonzero(st['keep'])
            Xa, Xb = feature_matrix(D,a,st,cols), feature_matrix(D,b,st,cols)
            k,c = rc.block_kernel(Xa,Xb)
            kernels['T',li] = (k,c)
            val,U = eigh(k,check_finite=False,subset_by_index=(max(0,len(k)-10),len(k)-1))
            take = val>max(val.max(),1)*1e-12
            A, B = U[:,take]*np.sqrt(val[take]), (c@U[:,take])/np.sqrt(val[take])
            kernels['PC10',li] = rc.block_kernel(A,B)
            del Xa,Xb
        def factory(arm,li,mask):
            key = (arm,li,mask.tobytes())
            if key not in cache:
                if len(cache)>=40: cache.popitem(last=False)
                cache[key] = KernelRidge(*kernels[arm,li],mask)
            return cache[key]
    nt, ne = len(D['targets']), len(te)
    output = {arm:np.full((nt,ne),np.nan) for arm in ['y','G']+(['T','GT','PC10'] if D['has_T'] else [])}
    p7, selections = np.full(nt,np.nan), []
    maskkeys = [np.asarray(tr[np.isfinite(D['Y'][tr,j])],'<i8').tobytes() for j in range(nt)]
    remaining = Counter(maskkeys)
    order = sorted(range(nt),key=lambda j:(maskkeys[j],j))
    for step,j in enumerate(order):
        target = D['targets'][j]
        lf = labels(D,j)
        ytr, yte = lf(tr,te)
        if ds == 'CUBIC_kernel' and scheme == 'genetic': yte = lf(p['evaluation_training_rows'],te)[1]
        mask = np.isfinite(ytr)
        pred,fit,eig = G.fit(tr[mask],ytr[mask],te)
        output['G'][j],output['y'][j] = pred,yte
        p7[j] = G.largest_share(tr[mask],ytr[mask],fit,eig,f'{ds}_{scheme}_{fold}')
        remaining[maskkeys[j]] -= 1
        if remaining[maskkeys[j]]==0:
            path = OUT / f'tmp/gwas/{ds}_{scheme}_{fold}' / (hashlib.sha256(maskkeys[j]).hexdigest()+'.npy')
            assert path.resolve().is_relative_to((OUT/'tmp/gwas').resolve())
            path.unlink(missing_ok=True)
        info = dict(target=target,G=dict(log_delta=fit['log_delta'],edge=fit['edge']))
        if D['has_T']:
            pos = {int(row):i for i,row in enumerate(tr)}
            oof = np.full(len(tr),np.nan)
            for a,b in levels[:-1]:
                ya,_ = lf(a,b)
                m = np.isfinite(ya)
                oof[[pos[int(r)] for r in b]] = G.fit(a[m],ya[m],b)[0]
            rG = dict(pred=pred,oof=oof,ytr=ytr)
            rT = tune_predict(D,levels,lf,lambda li,m:factory('T',li,m),True)
            rP = tune_predict(D,levels,lf,lambda li,m:factory('PC10',li,m))
            output['T'][j],output['PC10'][j] = rT['pred'],rP['pred']
            output['GT'][j],info['GT'] = rl.stack(rT,rG)
            info.update(T=rT['info'],PC10=rP['info'])
        selections.append(info)
        write(OUT / f'logs/progress_{ds}_{scheme}_{fold}.json',dict(updated_at=now(),pid=os.getpid(),completed=step+1,total=nt))
    temp = dest.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **output, p7=p7, test=te, targets=np.asarray(D['targets']))
    temp.replace(dest)
    write(dest.with_suffix('.json'),dict(dataset=ds,scheme=scheme,fold=fold,selections=selections,completed_at=now()))


def run_pathway(ds, target):
    verify_freeze()
    dest = OUT / f'results/pathway/{ds}_{target}.npz'
    if dest.exists(): return
    dest.parent.mkdir(parents=True,exist_ok=True)
    D = load(ds)
    j = D['targets'].index(target)
    pathcols = np.asarray(read(OUT / f'setup/{ds}/pathway_sets.json')[target],int)
    assert read(OUT / 'setup/h3_eligibility.json')[ds][target]['eligible']
    # A single label-independent seed stream gives sets 1..200 and calibration set 201.
    rng = np.random.default_rng([SEED,DATASETS.index(ds),j])
    priorities = np.array([rng.permutation(len(D['gene_names'])) for _ in range(201)],dtype=np.int32)
    pred = np.full((202,D['n']),np.nan)
    truth = np.full(D['n'],np.nan)
    selected = []
    lf = labels(D,j)
    for fold in range(len(D['parts']['random'])):
        p = part_for(D,'random',fold)
        levels = p['inner']+[(p['train'],p['test'])]
        states = [feature_fit(D,a) for a,b in levels]
        sizes = [int(st['keep'][pathcols].sum()) for st in states]
        assert min(sizes)>=10
        # Materialize only selected columns; no full transcriptome per random set.
        for r in range(202):
            def factory(li,mask):
                st = states[li]
                cols = pathcols[st['keep'][pathcols]] if r==0 else priorities[r-1][st['keep'][priorities[r-1]]][:sizes[li]]
                a,b = levels[li]
                return FastRidge(feature_matrix(D,a,st,cols),feature_matrix(D,b,st,cols),mask)
            result = tune_predict(D,levels,lf,factory)
            pred[r,p['test']] = result['pred']
            truth[p['test']] = result['yev']
        selected.append(sizes)
        write(OUT / f'logs/progress_pathway_{ds}_{target}.json',dict(updated_at=now(),pid=os.getpid(),folds_completed=fold+1))
    np.savez_compressed(dest.with_suffix('.tmp.npz'),prediction=pred,y=truth,training_pathway_sizes=np.array(selected))
    dest.with_suffix('.tmp.npz').replace(dest)


if __name__ == '__main__':
    if sys.argv[1]=='base': run_base(sys.argv[2],sys.argv[3],int(sys.argv[4]))
    elif sys.argv[1]=='pathway': run_pathway(sys.argv[2],sys.argv[3])
    else: raise ValueError('Unknown worker mode')
