"""Independent synthetic E-AG1--E-AG3 checks, node003 PBS lane only.

This module never loads observed setups or predictions. Its reference bootstrap
uses literal repeated-row indexing, rather than the production weight algebra.
"""
from __future__ import annotations

import numpy as np
import troles_ab as ab
import troles_runtime as rt


def _direct_r2(y, prediction):
    """R2 on [target, draw, repeated row], independent of weight moments."""
    valid = np.isfinite(y) & np.isfinite(prediction)
    count = valid.sum(axis=2)
    mean = np.divide(np.where(valid, y, 0.).sum(axis=2), count,
                     out=np.zeros_like(count, dtype=float), where=count > 0)
    predmean = np.divide(np.where(valid, prediction, 0.).sum(axis=2), count,
                         out=np.zeros_like(count, dtype=float), where=count > 0)
    ssy = np.where(valid, (y-mean[:, :, None])**2, 0.).sum(axis=2)
    ssp = np.where(valid, (prediction-predmean[:, :, None])**2, 0.).sum(axis=2)
    sse = np.where(valid, (y-prediction)**2, 0.).sum(axis=2)
    good = (count >= 50) & (ssy > 0) & (ssp > count*1e-24)
    return 1-np.divide(sse, ssy, out=np.full_like(ssy, np.nan), where=good)


def _direct_bootstrap(requests, B):
    n = requests[0]['values']['y'].shape[1]
    rng = np.random.default_rng(rt.SEED)
    result = np.full((B, len(requests)), np.nan)
    for first in range(0, B, 128):
        last = min(first+128, B)
        rows = rng.integers(0, n, size=(last-first, n))
        for k, request in enumerate(requests):
            if not request['n_targets']: continue
            values = request['values']
            y = values['y'][:, rows]
            effects = _direct_r2(y, values[request['numerator']][:, rows])
            if request['reference'] is not None:
                baseline = _direct_r2(y, values[request['reference']][:, rows])
                if request['ratio']:
                    effects = np.divide(effects, baseline, out=np.full_like(effects, np.nan), where=baseline != 0)
                else: effects -= baseline
            result[first:last, k] = np.median(effects, axis=0)
    return result


def _compare(requests, B):
    production = ab._line_bootstrap(requests, B)
    direct = _direct_bootstrap(requests, B)
    if not np.array_equal(np.isfinite(production), np.isfinite(direct)):
        raise AssertionError('Weighted/direct validity masks differ')
    np.testing.assert_allclose(production, direct, rtol=2e-10, atol=2e-10, equal_nan=True)
    return production


def run():
    rt.require_node()
    generator = np.random.default_rng(99173)
    n, targets = 90, 5
    latent = generator.normal(size=n)
    y = generator.normal(size=(targets, n)) + 2*latent
    first = .7*y + generator.normal(size=y.shape)
    second = .4*y + generator.normal(size=y.shape)
    # Missingness differs by arm; a line is sampled once globally and each
    # arm retains its original observed mask, as in the locked point metrics.
    y[0, :8] = np.nan
    first[1, :11] = np.nan
    second[2, 5:16] = np.nan
    data = dict(y=y, TG=first, TR=second, G=second, GT=first, T=first)
    a = ab._request(data, 'TR', 'TG')
    b = ab._request(data, 'GT', 'G', paired=True)
    ratio = ab._request(data, 'TG', 'T', ratio=True, eligible=[True, False, True, False, True])
    assert ratio['n_targets'] == 3
    for B in (1000, 10000):
        bootstrap = _compare([a, b, ratio], B)
        observed = ab.a_stat(data, B=B)
        expected = ab._bootstrap_result(a['theta'], bootstrap[:, 0], B, alternative='two-sided')
        for key in ('theta', 'p', 'lo', 'hi', 'valid_bootstraps', 'invalid_bootstraps', 'status'):
            if observed[key] != expected[key]: raise AssertionError('A result differs: ' + key)
        assert observed['B'] == B and not observed['targets_resampled']
        # Identical paired tissues require exactly zero D_B in every valid
        # draw. Independent line draws between tissues would fail this check.
        paired = ab.b_stat([data, data], B=B)
        assert paired['theta'] == 0 and paired['lo'] == 0 and paired['hi'] == 0 and paired['p'] == 1
        # The 99% boundary includes equality and excludes the next invalid draw.
        good = np.full(B, 1.)
        invalid = B//100
        good[:invalid] = np.nan
        passing = ab._bootstrap_result(1., good, B, alternative='two-sided')
        assert passing['status'] == 'OK' and passing['invalid_bootstraps'] == invalid
        assert passing['p'] == 1/(B-invalid+1)
        good[invalid] = np.nan
        failing = ab._bootstrap_result(1., good, B, alternative='greater')
        assert failing['status'] == 'not evaluable' and failing['p'] is None and failing['lo'] is None
    # Test actual invalid-draw propagation: this target is observed for only
    # 50 of 90 lines; many globally sampled draws have fewer than 50 labels.
    sparse = {key: value.copy() for key, value in data.items()}
    sparse['y'][3, :40] = np.nan
    sparse_request = ab._request(sparse, 'TR', 'TG')
    sparse_bootstrap = _compare([sparse_request], 1000)
    assert np.isnan(sparse_bootstrap).any()
    sparse_stat = ab.a_stat(sparse, B=1000)
    assert sparse_stat['status'] == 'not evaluable' and sparse_stat['invalid_bootstraps'] > 10
    # Constant predictions and <50 observed labels are excluded at the point
    # estimate, while a rare binary prediction becomes constant in some draws.
    constant = {key: value.copy() for key, value in data.items()}
    constant['TG'][4] = 1.
    assert ab._request(constant, 'TR', 'TG')['n_targets'] == targets-1
    binary = np.zeros((1, n))
    binary[0, 0] = 1.
    binary_data = dict(y=generator.normal(size=(1, n)), TG=binary, TR=generator.normal(size=(1, n)))
    binary_bootstrap = _compare([ab._request(binary_data, 'TR', 'TG')], 1000)
    assert np.isnan(binary_bootstrap).any()
    # Moment subtraction must remain stable for a large target offset.
    offset = {key: value+1e6 for key, value in data.items()}
    _compare([ab._request(offset, 'TR', 'TG')], 1000)
    result = dict(status='PASS', synthetic_only=True, inference_version=ab.INFERENCE_VERSION,
        tested_bootstrap_B=[1000, 10000], targets_resampled=False,
        reference='Literal jointly repeated row indices, fixed targets, separate per-arm observed masks.',
        checks=['weighted/direct R2 and bootstrap equivalence', 'shared tissue rows',
                'fixed target eligibility and missingness', '99% boundary',
                'invalid-draw exclusion and valid+1 p denominator', 'constant predictions',
                'minimum 50 observed draws', 'large target location offset'],
        checked_at=rt.now())
    rt.write(rt.OUT/'audit/synthetic_inference_selfcheck.json', result)
    return result


if __name__ == '__main__':
    run()
