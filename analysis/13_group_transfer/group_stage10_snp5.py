"""Canola's pre-specified D-SNP5 sensitivity without fixed-file edits.

The binding SNP decision defines a hemi-SNP-like marker separately in every
actual training set: no called homozygous non-reference (dosage 2) occurs in
that set.  This adapter restricts genotype columns immediately before the
fixed genotype kernel is constructed, for every inner and outer training set.
It then calls that exact fixed kernel and the unchanged four-layer battery.

Only G and GT are sensitivity outputs.  T and PC remain in the returned mapping
for runner compatibility; T's model is unchanged and PC is not an additional
pre-specified sensitivity.  No model is fitted by importing this module.

Use one sequential fit stream per worker process, as in the lane runners.  The
temporary module patch is process-local and restored even when a fit fails.
The cache facade namespaces all entries, so a caller may safely pass the same
bounded cache used by ordinary fits without reusing ordinary genotype states.
"""

from __future__ import annotations

import threading

import numpy as np

import group_models as frozen


_ORIGINAL_GENOTYPE_KERNEL = frozen._genotype_kernel
_PATCH_LOCK = threading.RLock()
_NAMESPACE = "stage10_canola_D_SNP5_actual_training_homozygous_nonreference"


class _SelectedColumns:
    """Array-like selected columns, materialising only requested row chunks."""

    def __init__(self, values, columns):
        self.values = values
        self.columns = np.asarray(columns, dtype=int)
        self.shape = (values.shape[0], len(self.columns))

    def __getitem__(self, index):
        rows, columns = index
        selected = self.columns[columns]
        if isinstance(rows, slice):
            # Slicing rows keeps a view; only the small selected column chunk
            # is copied.  This avoids a full selected-G copy in each worker.
            return self.values[rows, :][:, selected]
        if np.ndim(rows) == 0:
            return self.values[int(rows), selected]
        return self.values[np.ix_(np.asarray(rows, dtype=int), np.atleast_1d(selected))]


class _SensitivityCache:
    """Keep ordinary and D-SNP5 preprocessing states in disjoint cache keys."""

    def __init__(self, cache):
        self.cache = cache

    def get(self, key, factory):
        return self.cache.get((_NAMESPACE, key), factory)

    def stats(self):
        return dict(self.cache.stats(), sensitivity_namespace=_NAMESPACE)


def _snp5_genotype_kernel(G, tr, dataset):
    if dataset != "canola":
        raise ValueError("D-SNP5 is defined for canola only")
    tr = np.asarray(tr, dtype=int)
    keep = []
    for start in range(0, G.shape[1], frozen.FEATURE_CHUNK):
        stop = min(G.shape[1], start + frozen.FEATURE_CHUNK)
        training = np.asarray(G[tr, start:stop])
        # The prepared dosage is exactly 0/1/2 or NaN.  Missing calls do not
        # count as homozygous variants; no held-out genotype affects keep.
        keep.extend((start + np.flatnonzero(np.any(training == 2., axis=0))).tolist())
    view = _SelectedColumns(G, keep)
    k, cross, diagonal, info = _ORIGINAL_GENOTYPE_KERNEL(view, tr, dataset)
    info = dict(info,
                D_SNP5=True,
                snp5_markers_before_training_homozygous_filter=int(G.shape[1]),
                snp5_markers_after_training_homozygous_filter=int(len(keep)),
                snp5_markers_removed=int(G.shape[1] - len(keep)),
                snp5_rule="at least one dosage-2 call among this actual training set")
    return k, cross, diagonal, info


def train_predict_snp5(G, T, train, eval_rows, y=None, *, dataset="canola",
                       seed, cache=None, label_fn=None, inner=None):
    """Fit the fixed canola battery with per-inner/outer D-SNP5 filtering.

    Signature and return values follow ``group_models.train_predict``.  Training
    responses, partitions, grids, tuning, expression, and stacking algebra are
    inherited unchanged.  The scientific sensitivity concerns G and GT only.
    """
    if dataset.lower() != "canola":
        raise ValueError("D-SNP5 is defined for canola only")
    if cache is None:
        cache = frozen.BoundedKernelCache()
    scoped_cache = _SensitivityCache(cache)
    with _PATCH_LOCK:
        if frozen._genotype_kernel is not _ORIGINAL_GENOTYPE_KERNEL:
            raise RuntimeError("Another genotype-kernel patch is active in this worker")
        frozen._genotype_kernel = _snp5_genotype_kernel
        try:
            output = frozen.train_predict(
                G, T, train, eval_rows, y,
                dataset="canola", seed=seed, cache=scoped_cache,
                label_fn=label_fn, inner=inner)
        finally:
            frozen._genotype_kernel = _ORIGINAL_GENOTYPE_KERNEL
    output["metadata"]["sensitivity"] = dict(
        name="D-SNP5",
        layers=["G", "GT"],
        marker_rule="exclude markers with no dosage-2 call in the actual inner/outer training rows",
        feature_rule_scope="each inner training set and the outer training set independently",
        primary_frozen_model_module_unchanged=True,
        cache_namespace=_NAMESPACE)
    return output

