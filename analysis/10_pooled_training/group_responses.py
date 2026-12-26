"""Real responses from the analysis; no model fits or outcome summaries.

Each call fits its response transformation on the supplied actual training
rows. ``common`` uses the S0f reference rows solely for scoring. Predictions
remain on each arm's native response scale.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


class ResponseNA(ValueError):
    """A protocol-defined response NA, to retain as an explicit failed fit."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details

    def as_dict(self):
        return dict(reason=self.reason, **self.details)


class ResponseBuilder:
    def __init__(self, dataset, Y, *, covariates=None, aa_components=None,
                 target_names=None):
        self.dataset = dataset
        self.Y = np.asarray(Y, dtype=np.float64)
        self.target_names = list(target_names or [])
        self.C = None if covariates is None else np.asarray(covariates, dtype=np.float64)
        self.AA = None if aa_components is None else np.asarray(aa_components, dtype=np.float64)
        if self.Y.ndim != 2 or len(self.target_names) != self.Y.shape[1]:
            raise ValueError('Y/target_names shape mismatch')
        if dataset == 'WiDiv' and (self.C is None or len(self.C) != len(self.Y)
                                   or not np.isfinite(self.C).all()):
            raise ValueError('WiDiv requires aligned finite inherited technical C')
        if dataset == 'AMP' and (self.AA is None or self.AA.shape != (len(self.Y), 16)):
            raise ValueError('AMP requires aligned sixteen-component matrix')

    @classmethod
    def from_metadata(cls, directory, dataset):
        directory = Path(directory)
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8-sig'))
        data = meta['datasets'][dataset]
        arrays = data['arrays']
        load = lambda name: np.load(directory / arrays[name], mmap_mode='r', allow_pickle=False)
        return cls(dataset, load('Y'), target_names=data['target_names'],
                   covariates=load('C') if 'C' in arrays else None,
                   aa_components=load('AA16') if 'AA16' in arrays else None)

    def _columns(self, target_indices):
        if target_indices is None:
            return list(range(self.Y.shape[1]))
        if np.isscalar(target_indices):
            target_indices = [target_indices]
        return [self.target_names.index(i) if isinstance(i, str) else int(i) for i in target_indices]

    def native(self, train, evaluation, target_indices=None):
        """Return two row-local 2D arrays, as the fixed train_predict expects."""
        tr, ev = np.asarray(train, int), np.asarray(evaluation, int)
        cols = self._columns(target_indices)
        if len(tr) == 0:
            raise ResponseNA('empty_response_training_rows')
        ytr, yev = self.Y[np.ix_(tr, cols)].copy(), self.Y[np.ix_(ev, cols)].copy()
        names = [self.target_names[j] for j in cols]
        if self.dataset == 'WiDiv':
            xtr, xev = self.C[tr], self.C[ev]
            mu, sd = xtr.mean(0), xtr.std(0)
            keep = sd > 1e-12
            ztr = np.column_stack([np.ones(len(tr)), (xtr[:, keep] - mu[keep]) / sd[keep]])
            zev = np.column_stack([np.ones(len(ev)), (xev[:, keep] - mu[keep]) / sd[keep]])
            # Separate lstsq calls retain inherited per-target arithmetic.
            for j in range(len(cols)):
                finite = np.isfinite(ytr[:, j])
                if not finite.all() or not np.isfinite(yev[:, j]).all():
                    raise ResponseNA('nonfinite_response_rows', target=names[j])
                coef, *_ = np.linalg.lstsq(ztr[finite], ytr[finite, j], rcond=None)
                ytr[:, j] -= ztr @ coef
                yev[:, j] -= zev @ coef
        elif self.dataset == 'AMP' and 'AA_index' in names:
            a, b = self.AA[tr], self.AA[ev]
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ResponseNA('nonfinite_AA_index_components')
            mu, sd = a.mean(0), a.std(0)
            bad = np.flatnonzero(sd <= 1e-12)
            if len(bad):
                raise ResponseNA('AA_index_component_training_SD_le_1e-12',
                                 component_indices=bad.tolist())
            j = names.index('AA_index')
            ytr[:, j] = ((a - mu) / sd).mean(1)
            yev[:, j] = ((b - mu) / sd).mean(1)
        if not np.isfinite(ytr).all() or not np.isfinite(yev).all():
            raise ResponseNA('nonfinite_response_rows', targets=names)
        return ytr, yev

    def label_fn(self, target_indices=None):
        """Closure for the fixed group_models.train_predict(label_fn=...)."""
        cols = self._columns(target_indices)
        return lambda train, evaluation: self.native(train, evaluation, cols)

    def common(self, reference, evaluation, target_indices=None):
        """Shared held-out scoring response from S0f target-training rows."""
        return self.native(reference, evaluation, target_indices)[1]

