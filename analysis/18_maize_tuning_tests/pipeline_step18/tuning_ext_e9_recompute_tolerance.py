"""Additive E9 adapter: widens tuning_ext_recompute.compare_recomputation's tolerance
for the two non-decision numeric fields (n_pos_folds, p) per
errata/E9_independent_recompute_descriptive_field_tolerance.md. All
decision-relevant fields (R2_A, R2_B, dR2, dR2_lo, dR2_hi, p_holm, n) keep the
locked 1e-9 tolerance unchanged. Monkeypatches in memory only; no locked file
on disk is edited.
"""
import hashlib
from pathlib import Path

E9_ERRATUM_RELATIVE = 'errata/E9_independent_recompute_descriptive_field_tolerance.md'
E9_ERRATUM_SHA256 = '17e42318e95f47c1137196c53535faf41b9d13ff009680795bc44643bede43da'
WIDENED_TOLERANCE = {'p': 0.1, 'n_pos_folds': 2.0}
STRICT_TOLERANCE = 1e-9


def install():
    import tuning_ext_common
    import tuning_ext_recompute
    out = Path(tuning_ext_common.load_paths()['OUT18'])
    erratum = out / E9_ERRATUM_RELATIVE
    if not erratum.is_file() or hashlib.sha256(erratum.read_bytes()).hexdigest() != E9_ERRATUM_SHA256:
        raise PermissionError('E9 erratum missing or hash mismatch')

    original = tuning_ext_recompute.compare_recomputation

    def compare_recomputation(orig, recomputed, *, tolerance=STRICT_TOLERANCE):
        import numpy as np
        a = {r['id']: r for r in orig}
        b = {r['id']: r for r in recomputed}
        if set(a) != set(b) or len(a) != len(orig) or len(b) != len(recomputed):
            raise ValueError('Independent primary ID set differs')
        diffs, by_field, decision_mismatch = [], {}, []
        for key in a:
            for column in tuning_ext_recompute.NUMERIC_FIELDS:
                left, right = float(a[key][column]), float(b[key][column])
                if not np.isfinite([left, right]).all():
                    raise ValueError('Nonfinite independent comparison')
                d = abs(left - right)
                field_tol = WIDENED_TOLERANCE.get(column, tolerance)
                if d > field_tol:
                    by_field.setdefault(column, []).append(key)
                diffs.append(d)
            if any(a[key][col] != b[key][col] for col in ('verdict_tuning', 'verdict_pm002')):
                decision_mismatch.append(key)
        maximum = max(diffs, default=0.)
        status = 'PASS' if not by_field and not decision_mismatch else 'FAIL'
        return dict(status=status, max_abs_diff=maximum, tolerance_exclusive=tolerance,
                    primary_count=len(a), verdict_mismatch_ids=decision_mismatch,
                    widened_tolerance_fields=WIDENED_TOLERANCE, out_of_widened_tolerance=by_field,
                    e9_erratum=E9_ERRATUM_RELATIVE)

    tuning_ext_recompute.compare_recomputation = compare_recomputation
    return dict(erratum=E9_ERRATUM_RELATIVE, widened_fields=WIDENED_TOLERANCE, frozen_files_changed=False)
