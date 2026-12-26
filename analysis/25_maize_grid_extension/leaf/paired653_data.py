"""Frozen, named G+T -> M data access for paired653_v1.

prepare_fold returns training labels but no evaluation labels. Access the latter
explicitly with scoring_labels, after predictions/model selection are fixed.
This is an accidental-leakage guard, not a filesystem access-control mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modeling import FeatureTransform

DEFAULT_DATA = Path(__file__).resolve().parent / 'data/paired653_v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_ids(values, label='sample'):
    if np.asarray(values).ndim != 1 or pd.isna(values).any():
        raise ValueError(f'Missing or invalid {label} identifiers')
    values = np.asarray(values, dtype=str)
    if values.ndim != 1 or any(not x.strip() for x in values):
        raise ValueError(f'Invalid {label} identifiers')
    if len(set(values)) != len(values):
        raise ValueError(f'Duplicate {label} identifiers')
    return values


def align_by_id(source_ids, values, requested_ids):
    """Join exact identifiers, never infer identity from matrix row position."""
    source_ids = checked_ids(source_ids)
    requested_ids = checked_ids(requested_ids)
    values = np.asarray(values)
    if values.ndim < 1 or len(source_ids) != len(values):
        raise ValueError('Identifier count differs from matrix rows')
    lookup = {name: row for row, name in enumerate(source_ids)}
    if any(name not in lookup for name in requested_ids):
        raise ValueError('Requested identifier absent from source')
    return values[[lookup[name] for name in requested_ids]]


def _partition(train, evaluation, parent):
    for rows in (train, evaluation, parent):
        a = np.asarray(rows)
        if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
            raise ValueError('Split indices must be integer vectors')
        if len(set(rows)) != len(rows):
            raise ValueError('Duplicate split rows')
    if set(train) & set(evaluation) or set(train) | set(evaluation) != set(parent):
        raise ValueError('Split overlap or incomplete partition')


def validate_splits(document, ids, genetic_groups):
    ids = checked_ids(ids)
    if document['sample_ids'] != ids.tolist() or document['n_samples'] != len(ids):
        raise ValueError('Frozen split sample identifiers differ')
    if set(document['schemes']) != {'random', 'genetic'}:
        raise ValueError('Unexpected split schemes')
    groups = np.asarray(genetic_groups)
    if groups.shape != ids.shape:
        raise ValueError('Genetic group rows differ')
    all_rows = list(range(len(ids)))
    for scheme, outer in document['schemes'].items():
        if [x['outer_fold'] for x in outer] != list(range(5)):
            raise ValueError('Unexpected outer folds')
        tested = []
        for fold in outer:
            train, test = fold['train'], fold['test']
            _partition(train, test, all_rows)
            tested.extend(test)
            if scheme == 'genetic' and set(groups[train]) & set(groups[test]):
                raise ValueError('Genetic group crosses outer roles')
            if [x['inner_fold'] for x in fold['inner']] != list(range(3)):
                raise ValueError('Unexpected inner folds')
            validated = []
            for inner in fold['inner']:
                a, b = inner['train'], inner['validation']
                _partition(a, b, train)
                if inner['outer_test'] != test or (set(a) | set(b)) & set(test):
                    raise ValueError('Outer test appears in inner development data')
                if scheme == 'genetic' and set(groups[a]) & set(groups[b]):
                    raise ValueError('Genetic group crosses inner roles')
                validated.extend(b)
            if sorted(validated) != sorted(train):
                raise ValueError('Inner validation does not cover outer train exactly once')
        if sorted(tested) != all_rows:
            raise ValueError('Outer test does not cover cohort exactly once')


class FittedGTPreprocessor:
    """Accept only training G/T when fitting; freeze schema and fitted statistics."""

    def fit(self, g_train, t_train, train_ids, marker_names, gene_names):
        if hasattr(self, 'transforms'):
            raise ValueError('Already fitted; create a new preprocessor for another fold')
        self.train_ids = checked_ids(train_ids).copy()
        self.marker_names = checked_ids(marker_names, 'marker').copy()
        self.gene_names = checked_ids(gene_names, 'gene').copy()
        g_train, t_train = self._validate(g_train, t_train, self.train_ids,
                                        marker_names, gene_names)
        self.transforms = {'G': FeatureTransform('G').fit(g_train),
                           'T': FeatureTransform('T').fit(t_train)}
        for transform in self.transforms.values():
            for name in ('mean', 'scale', 'keep'):
                getattr(transform, name).flags.writeable = False
        return self

    def _validate(self, g, t, ids, marker_names, gene_names):
        ids = checked_ids(ids)
        g, t = np.asarray(g), np.asarray(t)
        if not np.array_equal(marker_names, self.marker_names) or not np.array_equal(gene_names, self.gene_names):
            raise ValueError('Predictor feature identifiers or order differ')
        if g.shape != (len(ids), len(self.marker_names)) or t.shape != (len(ids), len(self.gene_names)):
            raise ValueError('Predictor matrix shape differs from named schema')
        if np.isinf(g).any() or not np.isin(g[np.isfinite(g)], [0, 1, 2]).all():
            raise ValueError('G must contain diploid dosage 0/1/2 or NaN')
        if not np.isfinite(t).all() or (t < 0).any():
            raise ValueError('T must contain finite nonnegative log1p TPM')
        return g, t

    def transform(self, g, t, ids, marker_names, gene_names, *, evaluation=False):
        if not hasattr(self, 'transforms'):
            raise ValueError('Fit on a training partition first')
        if evaluation and set(checked_ids(ids)) & set(self.train_ids):
            raise ValueError('Training identifier passed as an evaluation sample')
        g, t = self._validate(g, t, ids, marker_names, gene_names)
        return self.transforms['G'].transform(g), self.transforms['T'].transform(t)

    def fingerprint(self):
        digest = hashlib.sha256()
        digest.update(json.dumps([self.train_ids.tolist(), self.marker_names.tolist(),
                                  self.gene_names.tolist()], ensure_ascii=False).encode())
        for name in ('G', 'T'):
            transform = self.transforms[name]
            for field in ('mean', 'scale', 'keep'):
                digest.update(np.ascontiguousarray(getattr(transform, field)).tobytes())
            digest.update(np.float64(transform.kernel_scale).tobytes())
        return digest.hexdigest()

    def save(self, path):
        """Archive the training identities, feature schema and training-only fit."""
        content = {'train_ids': self.train_ids, 'marker_names': self.marker_names,
                   'gene_names': self.gene_names, 'fingerprint': np.asarray(self.fingerprint())}
        for name, transform in self.transforms.items():
            for field in ('mean', 'scale', 'keep', 'kernel_scale'):
                content[name + '_' + field] = np.asarray(getattr(transform, field))
        np.savez_compressed(path, **content)


@dataclass(frozen=True)
class FoldInputs:
    scheme: str
    outer_fold: int
    inner_fold: int | None
    evaluation_role: str
    train_ids: np.ndarray
    evaluation_ids: np.ndarray
    G_train: np.ndarray
    T_train: np.ndarray
    Y_train: np.ndarray
    observed_train: np.ndarray
    G_evaluation: np.ndarray
    T_evaluation: np.ndarray
    marker_names: np.ndarray
    gene_names: np.ndarray
    metabolite_names: np.ndarray
    preprocessor: FittedGTPreprocessor


class Paired653Dataset:
    def __init__(self, path=DEFAULT_DATA):
        self.path = Path(path)
        self.audit = json.loads((self.path / 'completed.json').read_text(encoding='utf-8'))
        if not self.audit.get('complete'):
            raise ValueError('Pairing audit incomplete')
        # Verification is mandatory. Modifying validation rows creates a new data
        # version; it must not silently reuse this frozen dataset's identity.
        for name, expected in self.audit['output_sha256'].items():
            if sha256(self.path / name) != expected:
                raise ValueError(f'Frozen paired artifact changed: {name}')
        with np.load(self.path / 'inputs.npz', allow_pickle=False) as z:
            if set(z.files) != {'ids', 'G', 'T', 'marker_names', 'gene_names'}:
                raise ValueError('Unexpected data or outcome in predictor archive')
            self.ids = checked_ids(z['ids'])
            self.G, self.T = z['G'], z['T']
            self.marker_names, self.gene_names = z['marker_names'], z['gene_names']
        manifest = pd.read_csv(self.path / 'pairing_manifest.csv', dtype={'canonical': str})
        groups = align_by_id(manifest.canonical, manifest.genetic_group, self.ids)
        self.splits = json.loads((self.path / 'splits.json').read_text(encoding='utf-8'))
        validate_splits(self.splits, self.ids, groups)
        for array in (self.ids, self.G, self.T, self.marker_names, self.gene_names):
            array.flags.writeable = False

    def partition(self, scheme, outer_fold, inner_fold=None):
        if scheme not in self.splits['schemes'] or outer_fold not in range(5):
            raise ValueError('Unknown frozen outer partition')
        outer = self.splits['schemes'][scheme][outer_fold]
        if inner_fold is None:
            return np.asarray(outer['train']), np.asarray(outer['test']), 'outer_test'
        if inner_fold not in range(3):
            raise ValueError('Unknown frozen inner partition')
        inner = outer['inner'][inner_fold]
        return np.asarray(inner['train']), np.asarray(inner['validation']), 'validation'

    def fit_preprocessor(self, scheme, outer_fold, inner_fold=None):
        train, _, _ = self.partition(scheme, outer_fold, inner_fold)
        return FittedGTPreprocessor().fit(self.G[train], self.T[train], self.ids[train],
                                         self.marker_names, self.gene_names)

    def _labels_for(self, rows):
        with np.load(self.path / 'targets.npz', allow_pickle=False) as z:
            if set(checked_ids(z['ids'])) != set(self.ids):
                raise ValueError('Outcome identifiers differ from paired cohort')
            y = align_by_id(z['ids'], z['Y'], self.ids[rows])
            mask = align_by_id(z['ids'], z['observed_mask'], self.ids[rows])
            names = checked_ids(z['metabolite_names'], 'metabolite')
        if np.isinf(y).any() or not np.array_equal(mask, np.isfinite(y)):
            raise ValueError('Outcome observation mask differs')
        return y, mask, names

    def prepare_fold(self, scheme, outer_fold, inner_fold=None):
        train, evaluation, role = self.partition(scheme, outer_fold, inner_fold)
        pre = self.fit_preprocessor(scheme, outer_fold, inner_fold)
        g_train, t_train = pre.transform(self.G[train], self.T[train], self.ids[train], self.marker_names, self.gene_names)
        g_eval, t_eval = pre.transform(self.G[evaluation], self.T[evaluation], self.ids[evaluation],
                                       self.marker_names, self.gene_names, evaluation=True)
        y, observed, names = self._labels_for(train)
        return FoldInputs(scheme, outer_fold, inner_fold, role, self.ids[train], self.ids[evaluation],
                          g_train, t_train, y, observed, g_eval, t_eval,
                          self.marker_names[pre.transforms['G'].keep], self.gene_names[pre.transforms['T'].keep], names, pre)

    def scoring_labels(self, scheme, outer_fold, inner_fold=None):
        """Explicit evaluation-only access. Never pass this result into model fit."""
        _, evaluation, role = self.partition(scheme, outer_fold, inner_fold)
        y, mask, names = self._labels_for(evaluation)
        return {'ids': self.ids[evaluation], 'Y': y, 'observed_mask': mask,
                'metabolite_names': names, 'role': role}
