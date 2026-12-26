"""Training-only step12 feature construction, reusable across model families."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


@dataclass
class FeatureResult:
    train: np.ndarray
    eval: np.ndarray
    metadata: dict


def _id_hash(ids):
    return hashlib.sha256('\n'.join(np.asarray(ids).astype(str)).encode()).hexdigest()


class FeatureBuilder:
    def __init__(self, kind, filter_fraction=.5, top_k=None, technical=False,
                 maf=.05, density=1, marginal_k=None, pca_components=None,
                 seed=20261028, technical_hook=None):
        if kind not in ('T','G'):
            raise ValueError('kind must be T or G')
        if filter_fraction not in (.2,.5,.8) or maf not in (.01,.05) or density not in (1,2,4):
            raise ValueError('Feature parameter outside fixed candidate set')
        self.kind,self.filter_fraction,self.top_k = kind,filter_fraction,top_k
        self.technical,self.maf,self.density = technical,maf,density
        self.marginal_k,self.pca_components,self.seed = marginal_k,pca_components,seed
        self.technical_hook = technical_hook

    def fit_transform(self, X_train, X_eval, y_train, train_ids, eval_ids, outer_test_ids):
        """Return arrays and fitted state metadata; eval values never select columns.

        G scaling follows fixed geno_standardiser: call>=.9, train-only MAF,
        mean imputation, population standard deviation. T preserves fixed
        FeatureTransform threshold and training raw-variance ranking. Technical
        hooks run after training scaling, exactly as cc.build_blocks.
        """
        train_ids,eval_ids,outer_test_ids = map(np.asarray,(train_ids,eval_ids,outer_test_ids))
        assert len(np.unique(train_ids)) == len(train_ids)
        assert len(np.unique(eval_ids)) == len(eval_ids)
        assert not np.intersect1d(train_ids,eval_ids).size, 'Feature fitting includes evaluation rows'
        assert not np.intersect1d(train_ids,outer_test_ids).size, 'Feature fitting includes outer-test rows'
        X_train,X_eval = np.asarray(X_train),np.asarray(X_eval)
        y_train = np.asarray(y_train,float)
        assert X_train.ndim == X_eval.ndim == 2 and X_train.shape[1] == X_eval.shape[1]
        assert X_train.shape[0] == len(train_ids) == len(y_train)
        assert X_eval.shape[0] == len(eval_ids)
        if y_train.ndim == 1:
            assert np.isfinite(y_train).all(), 'Remove missing training labels before feature fitting'
        elif y_train.ndim == 2:
            assert np.isfinite(y_train).any(1).all(), 'Multitask feature rows require >=1 finite target'
        else:
            raise ValueError('y_train must be scalar-target or multitask matrix')
        candidates = np.arange(X_train.shape[1])[::self.density] if self.kind == 'G' else np.arange(X_train.shape[1])
        a = np.asarray(X_train[:,candidates],dtype=float)
        b = np.asarray(X_eval[:,candidates],dtype=float)
        finite = np.isfinite(a)
        count = finite.sum(0)
        mean = np.divide(np.where(finite,a,0.).sum(0),count,out=np.zeros(a.shape[1]),where=count>0)
        a = np.where(finite,a,mean)
        b = np.where(np.isfinite(b),b,mean)
        sd = a.std(0)
        if self.kind == 'T':
            keep = (sd > 1e-6) & ((a > np.log1p(.1)).mean(0) >= self.filter_fraction)
        else:
            freq = mean/2
            keep = (finite.mean(0) >= .9) & (np.minimum(freq,1-freq) >= self.maf)
        if not keep.any():
            raise ValueError('No features survive training-only quality filters')
        positions = np.flatnonzero(keep)
        if self.top_k is not None:
            positions = positions[np.argsort(-sd[positions]**2,kind='stable')[:int(self.top_k)]]
        self.columns_ = candidates[positions]
        self.mean_ = mean[positions]
        self.scale_ = sd[positions].copy()
        self.scale_[self.scale_ < (1e-6 if self.kind == 'T' else 1e-12)] = 1.
        a = (a[:,positions]-self.mean_)/self.scale_
        b = (b[:,positions]-self.mean_)/self.scale_
        if self.technical:
            if self.kind != 'T' or self.technical_hook is None:
                raise ValueError('technical=True requires leaf T and fixed data.technical_hook(fold)')
            a,b = self.technical_hook(a,b)
        if self.marginal_k is not None:
            if y_train.ndim != 1:
                raise ValueError('Marginal supervised feature selection is not specified for T11')
            y = y_train-y_train.mean()
            xc = a-a.mean(0)
            numerator = np.abs(xc.T@y)
            denominator = np.sqrt(np.sum(xc*xc,axis=0)*np.dot(y,y))
            corr = np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>1e-15)
            selected = np.argsort(-corr,kind='stable')[:int(self.marginal_k)]
            self.columns_ = self.columns_[selected]
            self.mean_,self.scale_ = self.mean_[selected],self.scale_[selected]
            a,b = a[:,selected],b[:,selected]
        self.pca_ = None
        effective_pca = None
        if self.pca_components is not None:
            from sklearn.decomposition import PCA
            effective_pca = min(int(self.pca_components),len(a)-1,a.shape[1])
            if effective_pca < 1:
                raise ValueError('Insufficient training rank for PCA')
            self.pca_ = PCA(n_components=effective_pca,svd_solver='full',random_state=self.seed)
            a = self.pca_.fit_transform(a)
            b = self.pca_.transform(b)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        self.metadata_ = dict(kind=self.kind,n_train=len(a),n_eval=len(b),n_input=X_train.shape[1],
            n_quality_pass=int(keep.sum()),n_selected=len(self.columns_),n_output=a.shape[1],
            filter_fraction=self.filter_fraction,top_k=self.top_k,maf=self.maf,density=self.density,
            marginal_k=self.marginal_k,technical=self.technical,pca_requested=self.pca_components,
            pca_effective=effective_pca,seed=self.seed,
            training_ids_sha256=_id_hash(train_ids),evaluation_ids_sha256=_id_hash(eval_ids),
            selected_columns_sha256=hashlib.sha256(np.asarray(self.columns_,dtype='<i8').tobytes()).hexdigest(),
            fit_excludes_evaluation=True,fit_excludes_outer_test=True,
            selection_order='density, quality, raw-training-variance top-k, training scaling, fixed technical hooks, marginal correlation, PCA',
            genotype_scaling='mean imputation and population SD as fixed geno_standardiser')
        return FeatureResult(np.ascontiguousarray(a),np.ascontiguousarray(b),self.metadata_)
