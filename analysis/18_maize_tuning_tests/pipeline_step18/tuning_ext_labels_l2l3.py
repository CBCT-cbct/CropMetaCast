"""Leakage-checked L2/L3 labels; no criterion, likelihood or performance output.

L2 calls step12Data's locked Cleaner. L3 calls the locked step16 LabelModel
through an injected initialized instance. Covariates must already be aligned
by IDs to the full GRM (390/1379 leaf or 1327 kernel), never position-guessed.
"""
import numpy as np
from tuning_ext_component_base import assert_scope, quiet_fitting, require_execution

COVARIATES = ('within_day_pos', 'log_IS_area', 'IS_rt', 'log_TIC', 'log1p_sat_scans')
L2_TARGETS = ('Oleic acid', 'Linoleic acid', 'log2(Oleic/Linoleic)')


def l2_labels(data, fold, paths):
    require_execution(paths, 'E-R12')
    assert_scope(fold)
    if fold['tissue'] != 'kernel' or fold['target'] not in L2_TARGETS:
        raise ValueError('L2 is restricted to the three fixed fatty-acid targets')
    with quiet_fitting():
        cleaner = data._get_cleaner()
        train, evaluation = cleaner.matrix([fold['target']], fold['train_rows'],
            fold['eval_rows'], variant='L2', context='tuning_ext/labels')
    # The Cleaner retains fitting diagnostics; discard them without serialization.
    if hasattr(cleaner, 'records'):
        cleaner.records.clear()
    return dict(train_rows=np.asarray(fold['train_rows']).copy(),
                eval_rows=np.asarray(fold['eval_rows']).copy(),
                y_train=np.asarray(train)[:, 0], y_evaluation=np.asarray(evaluation)[:, 0],
                training_label='L2')


def l3_labels(model, raw, fold, covariates, paths, *, zero_covariates=False):
    require_execution(paths, 'E-R12')
    assert_scope(fold)
    if (fold['tissue'], fold['target']) not in (('leaf', 'D-malic acid'), ('kernel', 'Lysine')):
        raise ValueError('L3 is restricted to D-malic acid and Lysine')
    rows = np.asarray(fold['train_rows'], dtype=int)
    days = np.asarray(model.days).astype(str)
    missing = np.isin(np.char.lower(days[rows]), ('na', 'nan', 'nat', 'none', ''))
    retained = rows[~missing]
    if len(retained) < 10:
        raise ValueError('Too few L3 training rows after missing-day exclusions')
    C = np.asarray(covariates, dtype=float)
    if C.ndim != 2 or C.shape[0] != len(model.days) or (C.shape[1] != 5 and not zero_covariates):
        raise ValueError('L3 covariates require five fixed columns on the full aligned cohort')
    used = C[:, :0] if zero_covariates else C
    fit_fold = dict(fold, train_rows=retained)
    assert_scope(fit_fold)
    with quiet_fitting():
        train, evaluation, information = model.fit(np.asarray(raw), retained,
            fold['eval_rows'], Craw=used, details=False)
    del information
    if not np.isfinite(train).all() or not np.isfinite(evaluation).all():
        raise ValueError('L3 generated nonfinite labels')
    return dict(train_rows=retained, eval_rows=np.asarray(fold['eval_rows']).copy(),
                y_train=np.asarray(train), y_evaluation=np.asarray(evaluation),
                excluded_missing_day_rows=rows[missing], training_label='L3',
                covariate_columns=[] if zero_covariates else list(COVARIATES))


def training_adapter(model, raw, covariates, paths):
    """Replace only training labels/rows; inner and outer evaluation stay L1."""
    def transform(fold):
        labels = l3_labels(model, raw, fold, covariates, paths)
        index = {int(row): j for j, row in enumerate(fold['train_rows'])}
        keep = [index[int(row)] for row in labels['train_rows']]
        new = dict(fold)
        for key in ('train_rows', 'train_ids', 'G_train_rows'):
            new[key] = np.asarray(fold[key])[keep]
        new['y_train'] = labels['y_train']
        new['label'] = 'L3'
        new['tuning_ext_missing_day_exclusions'] = labels['excluded_missing_day_rows']
        assert_scope(new)
        return new
    return transform
