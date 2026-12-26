"""step12 effective-fold data adapter; fixed label math and strict row audit.

This module does not launch model jobs or certify all of G4. Caller-supplied
cache_dir is the sole write destination, for the shared genotype mmap and L2
eigensystems. Fold indices are tissue-local: leaf=1379, kernel=1327.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import types

import numpy as np
import pandas as pd

from g2_frozen import FrozenRuntime, sha256


LEAF_TARGETS = ['D-glucose', 'Fructose', 'D-malic acid', 'log2(Glc/Suc)', 'log2(Fru/Suc)']
KERNEL_TARGETS = ['Sucrose', 'Raffinose', 'Oleic acid', 'Linoleic acid', 'Palmitic acid',
                  'log2(Oleic/Linoleic)', 'Lysine', 'Methionine', 'AA_index']
L2_TARGETS = ['Oleic acid', 'Linoleic acid', 'log2(Oleic/Linoleic)']


def row_hash(rows):
    return hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()


def assert_disjoint(train, evaluation, outer_test, *, inner=False):
    train, evaluation, outer_test = (np.asarray(a) for a in (train, evaluation, outer_test))
    assert len(np.unique(train)) == len(train), 'Duplicate training rows'
    assert len(np.unique(evaluation)) == len(evaluation), 'Duplicate evaluation rows'
    assert not np.intersect1d(train, evaluation).size, 'Training/evaluation leakage'
    assert not np.intersect1d(train, outer_test).size, 'Outer-test row entered fitting'
    if inner:
        assert not np.intersect1d(evaluation, outer_test).size, 'Outer-test row entered tuning'


class step12Data:
    def __init__(self, project, data, design_dir, cache_dir):
        self.project, self.data = Path(project), Path(data)
        self.design_dir, self.cache_dir = Path(design_dir), Path(cache_dir)
        if (self.design_dir/'effective').is_dir():
            self.design_dir = self.design_dir/'effective'
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rt = FrozenRuntime(self.project, self.data).build()
        self.cc, self.r4 = self.rt.cc, self.rt.r4
        self.leaf_ids = self.r4.grm_all()[0]
        self.kernel_ids = self.rt.kernel['ids'].astype(str)
        self.ids = dict(leaf=self.leaf_ids, kernel=self.kernel_ids)
        self.K = dict(leaf=self.r4.grm_all()[1], kernel=self.rt.kernel['K'])
        self.T = self.r4.cubic()['co'].T
        self.audit_records = []
        self.design = {}
        hashes = self.rt.read_json(self.design_dir/'effective_partition_hashes.json')['files']
        by_name = {Path(k).name: v for k,v in hashes.items()}
        for tissue in ('leaf', 'kernel'):
            for scheme in ('random', 'genetic'):
                path = self.design_dir/f'partitions_{tissue}_{scheme}.json'
                assert sha256(path) == by_name[path.name], 'Effective design hash mismatch'
                doc = self.rt.read_json(path)
                assert doc['schema'] == 'step12_effective_partitions_v1'
                assert doc['g1_status'] == 'pass' and len(doc['partitions']) == 7
                assert doc['seed'] == 20261028
                expected_ids = self.leaf_ids[:390] if tissue == 'leaf' else self.kernel_ids
                assert np.array_equal(np.asarray(doc['ids']).astype(str), expected_ids)
                self.design[tissue, scheme] = doc
        path = self.design_dir/'leaf_extension_exclusions.json'
        assert sha256(path) == by_name[path.name], 'Extension design hash mismatch'
        self.extensions = self.rt.read_json(path)
        assert self.extensions['status'] == 'pass'
        r5 = self.rt.extract('tuning_r5_labels', self.data/'meta/step5/step5_common.py',
            ['cubic_name', 'metabolome1379', 'labels_any'],
            dict(r4=self.r4, _cache={}, METABOLOME_1379=str(self.data/'meta/step3/cubic_leaf_metabolome85_log2.csv')))
        # Preload through the audited reader; the extracted original accessor reuses it.
        r5._cache['m85'] = self.rt.read_csv(self.data/'meta/step3/cubic_leaf_metabolome85_log2.csv').set_index('genotype')
        self.r6 = self.rt.extract('tuning_r6_labels', self.data/'meta/step6/step6_common.py',
            ['RATIOS', 'is_ratio', 'ratio_from_table', 'labels6', 'ext_labels6'], dict(r4=self.r4, r5=r5))
        self.leaf_raw = {t: np.r_[self.r6.labels6(t), self.r6.ext_labels6(t)] for t in LEAF_TARGETS}
        self.leaf_order = np.r_[self.r4.cubic()['order'], self.r4.extended().sample_no.to_numpy(float)]
        common = self.rt.extract('tuning_kernel_constants',
            self.project/'reports/step8_20261023/kernel/scripts/kernel_common.py', ['AA'])
        self.AA = common.AA
        self.kernel_labels = self.rt.extract('tuning_kernel_labels',
            self.project/'reports/step8_20261023/kernel/scripts/kernel_labels.py', ['labels'],
            dict(cc=self.cc, AA=self.AA)).labels
        self.kernel_raw = {}
        cols = {v:i for i,v in enumerate(self.rt.kernel['compounds'])}
        for target in KERNEL_TARGETS:
            if target == 'AA_index':
                complete = np.isfinite(self.rt.kernel['Y'][:, [cols[t] for t in self.AA]]).all(1)
                self.kernel_raw[target] = np.where(complete, 0., np.nan)
            elif target == 'log2(Oleic/Linoleic)':
                self.kernel_raw[target] = self.rt.kernel['Y'][:, cols['Oleic acid']]-self.rt.kernel['Y'][:, cols['Linoleic acid']]
            else:
                self.kernel_raw[target] = self.rt.kernel['Y'][:, cols[target]]
        qc = self.rt.read_csv(self.data/'results/qc_rnaseq_quantified_lines.csv').set_index('line')
        self.flowcell = qc.loc[self.leaf_ids[:390], 'flowcell'].astype(str).to_numpy()
        self.tech_batch = self.rt.extract('tuning_batch_hooks', self.data/'meta/step3/step3_common.py',
                                          ['batch_hook', 'compose'], dict(MIN_BATCH_N=5))
        self.tech_order = self.rt.extract('tuning_order_hooks', self.data/'meta/pipeline_core.py',
                                          ['order_basis', 'order_residual_hook'])
        self._cleaner = None
        self._fold_cache = {}
        self.prepare_genotypes()

    def prepare_genotypes(self):
        source = self.rt.observe(self.data/'geno/cubic_grid20kb.npz')
        digest = self.rt.inputs[str(source)]['sha256']
        destination = self.cache_dir/f'genotypes_{digest[:16]}_float32.npy'
        metadata = destination.with_suffix('.json')
        with np.load(source, allow_pickle=False) as z:
            self.genotype_ids = z['ids'].astype(str)
            self.marker_names = z['marker_names'].astype(str)
            self.chrom_pos = z['chrom_pos']
            if not destination.exists():
                lock = destination.with_suffix('.lock')
                owned = False
                deadline = time.monotonic()+120
                while not destination.exists():
                    try:
                        fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
                        os.close(fd)
                        owned = True
                        break
                    except FileExistsError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Genotype preparation lock remains: '+str(lock))
                        time.sleep(.2)
                if owned:
                    try:
                        if not destination.exists():
                            temp = destination.with_name(destination.stem+f'.{os.getpid()}.tmp.npy')
                            np.save(temp, np.asarray(z['G'], dtype=np.float32), allow_pickle=False)
                            os.replace(temp, destination)
                    finally:
                        lock.unlink()
        self.G = np.load(destination, mmap_mode='r', allow_pickle=False)
        assert self.G.dtype == np.float32 and self.G.shape == (1428, 90256)
        assert not self.G.flags.writeable
        record = dict(source_sha256=digest, source=str(source), path=str(destination),
                      shape=list(self.G.shape), dtype=str(self.G.dtype), readonly=True)
        if metadata.exists():
            old = json.loads(metadata.read_text(encoding='utf-8'))
            assert old['source_sha256'] == digest and old['shape'] == record['shape']
        else:
            temp = metadata.with_name(metadata.name+f'.{os.getpid()}.tmp')
            temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(temp, metadata)
        self.genotype_mmap = record
        lookup = {v:i for i,v in enumerate(self.genotype_ids)}
        assert len(lookup) == len(self.genotype_ids)
        self.genotype_rows = {t: np.asarray([lookup[v] for v in ids], int) for t,ids in self.ids.items()}

    def _get_cleaner(self):
        if self._cleaner is None:
            from scipy.linalg import cho_factor, cho_solve
            from scipy.optimize import minimize
            setup = self.project/'reports/step8_20261023/kernel/setup'
            meta = self.rt.read_csv(setup/'seed_acquisition_times_QC_only.csv').set_index('genotype')
            assert meta.index.is_unique
            meta = meta.loc[self.kernel_ids]
            days = pd.to_datetime(meta.acquisition_time).dt.strftime('%Y-%m-%d').fillna('NA').to_numpy(str)
            if np.any(days == 'NA'):
                raise ValueError('L2 requires observed real acquisition days for every kernel row')
            d = dict(self.rt.kernel, K=np.asarray(self.rt.kernel['K'], dtype=float), days=days)
            module = self.rt.extract('tuning_frozen_l2',
                self.project/'reports/step10_20261024/label_cleaning/scripts/stage10_l2.py', ['Cleaner'],
                # Original Cleaner writes spectral npz non-atomically; isolate
                # worker paths while preserving its complete fixed math.
                dict(hashlib=hashlib, CACHE=self.cache_dir/'l2'/f'worker_{os.getpid()}', cho_factor=cho_factor,
                     cho_solve=cho_solve, minimize=minimize))
            self._cleaner = module.Cleaner(d, self.cc, 'kernel')
        return self._cleaner

    def fold(self, tissue, target, scheme, outer_fold, label='L1', inner_fold=None, genotype_extended=False):
        if tissue not in ('leaf', 'kernel') or scheme not in ('random', 'genetic'):
            raise ValueError('Unknown tissue/scheme')
        if target not in (LEAF_TARGETS if tissue == 'leaf' else KERNEL_TARGETS):
            raise ValueError('Target outside step12 primary targets')
        if label not in ('L1', 'L2'):
            raise ValueError('Training label must be L1 or L2')
        if label == 'L2' and (tissue != 'kernel' or target not in L2_TARGETS):
            raise ValueError('L2 allowed only for the three prescribed kernel fatty-acid targets')
        if tissue != 'leaf' and genotype_extended:
            raise ValueError('Extended training is leaf only')
        key = (tissue,target,scheme,int(outer_fold),label,inner_fold,bool(genotype_extended))
        if key in self._fold_cache:
            return self._fold_cache[key]
        part = self.design[tissue,scheme]['partitions'][outer_fold]
        assert int(part['outer']) == int(outer_fold)
        outer_test = np.asarray(part['test'], int)
        if inner_fold is None:
            core, evaluation = np.asarray(part['train'],int), outer_test.copy()
        else:
            if not 0 <= inner_fold < 6:
                raise ValueError('inner_fold must be 0..5')
            core, evaluation = (np.asarray(v,int) for v in part['inner'][inner_fold])
        train = core.copy()
        if genotype_extended:
            ext = self.extensions['schemes'][scheme][outer_fold]
            assert ext['outer'] == outer_fold
            allowed = (ext['outer_train_extra_all1379_indices'] if inner_fold is None else
                       ext['inner_train_extra_all1379_indices'][inner_fold])
            train = np.r_[core, np.asarray(allowed,int)]
        original_sizes = dict(core_train=len(core),train=len(train),evaluation=len(evaluation))
        raw = self.leaf_raw[target] if tissue == 'leaf' else self.kernel_raw[target]
        core = core[np.isfinite(raw[core])]
        train = train[np.isfinite(raw[train])]
        evaluation = evaluation[np.isfinite(raw[evaluation])]
        assert_disjoint(train,evaluation,outer_test,inner=inner_fold is not None)
        assert len(core) >= 10 and len(train) >= 10 and len(evaluation) > 0
        assert set(core).issubset(set(train))
        if scheme == 'genetic':
            assert np.max(self.K[tissue][np.ix_(train,outer_test)]) <= self.r4.TAU
            if genotype_extended and inner_fold is not None:
                extras = train[train >= 390]
                if len(extras):
                    assert np.max(self.K[tissue][np.ix_(extras,evaluation)]) <= self.r4.TAU
        if tissue == 'leaf':
            # G labels can use allowed extras; all arms share core-only evaluation labels.
            a,_ = self.cc.order_residual_labels(raw,self.leaf_order)(train,evaluation)
            _,b = self.cc.order_residual_labels(raw,self.leaf_order)(core,evaluation)
            ytrain,yeval = a[train],b[evaluation]
        else:
            ytrain,yeval = self.kernel_labels(self.rt.kernel,[target],train,evaluation,'L1')
            ytrain,yeval = ytrain[:,0],yeval[:,0]
            if label == 'L2':
                ytrain,_ = self._get_cleaner().matrix([target],train,evaluation,variant='L2',
                    context=f'step12/{scheme}/outer{outer_fold}/inner{inner_fold}')
                ytrain = ytrain[:,0]
        assert np.isfinite(ytrain).all() and np.isfinite(yeval).all()
        ids = self.ids[tissue]
        audit = dict(tissue=tissue,target=target,scheme=scheme,outer_fold=int(outer_fold),inner_fold=inner_fold,
                     training_label=label,evaluation_label='L1',genotype_extended=bool(genotype_extended),
                     original_counts=original_sizes,actual_train_count=len(train),actual_eval_count=len(evaluation),
                     training_rows_sha256=row_hash(train),evaluation_rows_sha256=row_hash(evaluation),
                     eval_label_fit_rows_sha256=row_hash(core),outer_test_rows_sha256=row_hash(outer_test),
                     fit_excludes_outer_test=True,fit_excludes_current_evaluation=True,
                     evaluation_labels='L1 fitted on current effective core training rows; identical across arms',
                     missing_label_rows_removed_before_feature_fit=True)
        result = dict(tissue=tissue,target=target,scheme=scheme,outer_fold=int(outer_fold),inner_fold=inner_fold,
                      label=label,train_rows=train,eval_rows=evaluation,train_ids=ids[train],eval_ids=ids[evaluation],
                      core_train_rows=core,outer_test_rows=outer_test,outer_test_ids=ids[outer_test],
                      y_train=ytrain,y_eval=yeval,G_train_rows=self.genotype_rows[tissue][train],
                      G_eval_rows=self.genotype_rows[tissue][evaluation],audit=audit)
        # Freeze views so downstream estimators cannot silently alter label or design caches.
        for value in result.values():
            if isinstance(value,np.ndarray):
                value.setflags(write=False)
        self.audit_records.append(audit)
        self._fold_cache[key] = result
        return result

    def features(self, fold, kind='G'):
        assert_disjoint(fold['train_ids'],fold['eval_ids'],fold['outer_test_ids'],inner=fold['inner_fold'] is not None)
        if kind == 'G':
            return self.G[fold['G_train_rows']],self.G[fold['G_eval_rows']]
        if kind == 'T':
            if fold['tissue'] != 'leaf' or np.any(fold['train_rows'] >= 390):
                raise ValueError('Transcriptome unavailable for kernel/extended leaf rows')
            return self.T[fold['train_rows']],self.T[fold['eval_rows']]
        raise ValueError('kind must be T or G')

    def multitask_leaf_fold(self, scheme, outer_fold, inner_fold=None):
        """Union of rows with >=1 available target, with five independent L1 fits.

        Missing entries remain NaN. Model code must apply a per-target mask and
        training-only target scales; taking a complete-case intersection is not
        permitted for T11.
        """
        key = ('leaf','__multitask_leaf__',scheme,int(outer_fold),'L1',inner_fold,False)
        if key in self._fold_cache:
            return self._fold_cache[key]
        individual = [self.fold('leaf',t,scheme,outer_fold,inner_fold=inner_fold) for t in LEAF_TARGETS]
        train = np.unique(np.concatenate([f['train_rows'] for f in individual]))
        evaluation = np.unique(np.concatenate([f['eval_rows'] for f in individual]))
        outer_test = individual[0]['outer_test_rows']
        assert_disjoint(train,evaluation,outer_test,inner=inner_fold is not None)
        ytrain = np.full((len(train),len(LEAF_TARGETS)),np.nan)
        yeval = np.full((len(evaluation),len(LEAF_TARGETS)),np.nan)
        for j,f in enumerate(individual):
            ytrain[np.searchsorted(train,f['train_rows']),j] = f['y_train']
            yeval[np.searchsorted(evaluation,f['eval_rows']),j] = f['y_eval']
        assert np.isfinite(ytrain).any(axis=1).all() and np.isfinite(yeval).any(axis=1).all()
        audit = dict(tissue='leaf',target='__multitask_leaf__',targets=list(LEAF_TARGETS),scheme=scheme,
                     outer_fold=int(outer_fold),inner_fold=inner_fold,training_label='L1',evaluation_label='L1',
                     training_rows_sha256=row_hash(train),evaluation_rows_sha256=row_hash(evaluation),
                     target_label_fit_rows_sha256=[f['audit']['training_rows_sha256'] for f in individual],
                     target_finite_training_counts=np.isfinite(ytrain).sum(0).tolist(),
                     target_finite_evaluation_counts=np.isfinite(yeval).sum(0).tolist(),
                     feature_rows='union of effective core rows with at least one finite target',
                     label_fits='independent per target on its finite actual training rows',
                     fit_excludes_outer_test=True,fit_excludes_current_evaluation=True)
        result = dict(tissue='leaf',target='__multitask_leaf__',targets=list(LEAF_TARGETS),scheme=scheme,
                      outer_fold=int(outer_fold),inner_fold=inner_fold,label='L1',train_rows=train,eval_rows=evaluation,
                      core_train_rows=train,outer_test_rows=outer_test,train_ids=self.leaf_ids[train],
                      eval_ids=self.leaf_ids[evaluation],outer_test_ids=self.leaf_ids[outer_test],
                      y_train=ytrain,y_eval=yeval,G_train_rows=self.genotype_rows['leaf'][train],
                      G_eval_rows=self.genotype_rows['leaf'][evaluation],audit=audit)
        for value in result.values():
            if isinstance(value,np.ndarray):
                value.setflags(write=False)
        self.audit_records.append(audit)
        self._fold_cache[key] = result
        return result

    def technical_hook(self, fold):
        if fold['tissue'] != 'leaf' or np.any(fold['train_rows'] >= 390):
            raise ValueError('Technical T hook requires core leaf rows')
        assert_disjoint(fold['train_ids'],fold['eval_ids'],fold['outer_test_ids'],inner=fold['inner_fold'] is not None)
        hook = self.tech_batch.compose(self.tech_batch.batch_hook(self.flowcell),
                                      self.tech_order.order_residual_hook(self.leaf_order[:390]))
        tr,ev = fold['train_rows'],fold['eval_rows']
        return lambda X,Y: hook(X,Y,tr,ev)

    def manifest(self):
        frozen = self.rt.manifest()
        frozen['note'] = ('Fixed mathematical functions are reused from the G2 source loader; '
            'step12Data.fold uses only hash-verified design/effective 7x6 indices, shared retained '
            'leaf core rows and allowed extension rows. Inner labels are refitted on actual inner '
            'training rows. Legacy five-fold functions remain loaded for provenance but are not '
            'called by step12Data.fold. This is not a new G2 run.')
        return dict(frozen=frozen,genotype_mmap=self.genotype_mmap,
                    fold_audits=self.audit_records,
                    l2_records=[] if self._cleaner is None else self._cleaner.records,
                    gate4_scope='Runtime assertions for returned data/labels only; not full family/model G4 approval')
