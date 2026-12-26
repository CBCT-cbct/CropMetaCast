"""Training-only, label-free expression feature universes and matched controls.

Nothing in this module reads metabolite labels, evaluation rows, fold outcomes or
prediction scores. The annotation is external (CornCyc, projected to B73v5 and
frozen in data/optimization_pathways/features.npz); every statistic used to bin
genes must come from the T preprocessor already fitted on the current training
partition. build_universes neither reads nor writes any file.

Positions returned by build_universes index the QC-kept expression matrix, that
is the output of FeatureTransform('T').transform, not the original 39756-column
order. Callers must not reuse them against the unfiltered matrix.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

# Terminal transcript suffix, e.g. Zm00001eb000010_T001. Used only to explain a
# failed exact match; suffix-insensitive matching is never performed.
TRANSCRIPT_SUFFIX = re.compile(r'_T\d+$')
DEFAULT_SEEDS = (20260915, 20260916, 20260917)


def _checked_names(values, label):
    """One-dimensional, non-blank, unique string identifiers."""
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f'{label} must be a non-empty one-dimensional array of names')
    if array.dtype.kind == 'O':
        if any(not isinstance(item, str) for item in array.tolist()):
            raise ValueError(f'{label} must contain only strings')
    elif array.dtype.kind not in 'US':
        raise ValueError(f'{label} must contain string identifiers, not {array.dtype}')
    array = array.astype(str)
    if any(not item.strip() for item in array.tolist()):
        raise ValueError(f'{label} must not contain blank names')
    unique, counts = np.unique(array, return_counts=True)
    if len(unique) != len(array):
        raise ValueError(f'{label} contains duplicate names: {unique[counts > 1][:5].tolist()}')
    return array


def _quantile_bins(values, bins):
    """Training-only quantile edges; ties fall deterministically into the upper bin."""
    edges = (np.quantile(values, np.arange(1, bins) / bins) if bins > 1
             else np.empty(0, dtype=np.float64))
    return np.searchsorted(edges, values, side='right').astype(np.int64), edges


def load_enzyme_names(annotation_path, predictor_names, *,
                      gene_id_key='expression_gene_ids', index_key='enzyme_indices'):
    """Enzyme-annotated transcript IDs, verified by name against predictor_names.

    The annotation archive stores its own gene-name vector; enzyme_indices are
    positions into that vector, never into predictor_names. Every resolved name
    must appear exactly once in predictor_names as an exact string. Transcript
    suffixes are never stripped and positional alignment is never assumed.

    Returns a lexicographically sorted array of unique names.
    """
    predictors = _checked_names(predictor_names, 'predictor_names')
    path = Path(annotation_path)
    with np.load(path, allow_pickle=False) as archive:
        for key in (gene_id_key, index_key):
            if key not in archive.files:
                raise ValueError(f'Annotation archive {path.name} has no array named {key!r}')
        annotated = _checked_names(archive[gene_id_key], gene_id_key)
        indices = np.asarray(archive[index_key])
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError(f'{index_key} must be a non-empty one-dimensional index vector')
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f'{index_key} must contain integer positions into {gene_id_key},'
                         f' not {indices.dtype}')
    if indices.min() < 0 or indices.max() >= len(annotated):
        raise ValueError(f'{index_key} contains positions outside {gene_id_key}'
                         f' (valid range 0..{len(annotated) - 1})')
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f'{index_key} contains duplicate positions')
    selected = annotated[indices]
    known = set(predictors.tolist())
    missing = [name for name in selected.tolist() if name not in known]
    if missing:
        stripped = {TRANSCRIPT_SUFFIX.sub('', name) for name in known}
        near = [name for name in missing if TRANSCRIPT_SUFFIX.sub('', name) in stripped]
        detail = ('; ' + f'{len(near)} of them would match only after removing a transcript'
                  ' suffix, which is refused') if near else ''
        raise ValueError(f'{len(missing)} annotated enzyme transcript IDs are absent from'
                         f' predictor_names (e.g. {missing[:5]}){detail}')
    return np.unique(selected)


def build_universes(gene_names, keep_mask, train_mean, train_sd, enzyme_names,
                    seeds=DEFAULT_SEEDS, bins=5):
    """Label-free feature universes plus expression-matched random controls.

    All of gene_names, keep_mask, train_mean and train_sd describe the same
    unfiltered predictor columns and must therefore share one length: they come
    from a single FeatureTransform('T') fitted on this training partition, whose
    .keep, .mean and .scale are stored over the full column set. train_mean and
    train_sd are the pre-filtering ln(1+TPM) statistics of that fit.

    Random controls match the enzyme universe cell by cell in a bins x bins grid
    of training mean and training SD quantiles. Within a cell the candidate pool
    is every QC-passing gene, so a control may contain enzyme genes by chance;
    that keeps every cell solvable and adds no second biological filter. The
    realised overlap is reported in the metadata. Candidates are sorted by gene
    name before sampling, so the draw does not depend on incoming column order.

    Returns (universes, metadata). Universe values are int64 positions into the
    QC-kept matrix; metadata is JSON-serializable.
    """
    names = _checked_names(gene_names, 'gene_names')
    total = len(names)
    mask = np.asarray(keep_mask)
    if mask.dtype != np.bool_:
        raise ValueError('keep_mask must be the boolean keep vector of the fitted T'
                         f' preprocessor, not {mask.dtype}')
    if mask.shape != (total,):
        raise ValueError(f'keep_mask has shape {mask.shape} but gene_names has {total} entries')
    statistics = {}
    for label, values in (('train_mean', train_mean), ('train_sd', train_sd)):
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (total,):
            raise ValueError(f'{label} must hold one training statistic per gene_names entry'
                             f' ({total}); got shape {array.shape}')
        if not np.isfinite(array).all():
            raise ValueError(f'{label} must be finite for every gene')
        statistics[label] = array
    if (statistics['train_sd'] < 0).any():
        raise ValueError('train_sd must be nonnegative')
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('bins must be a positive integer')
    bins = int(bins)
    seed_list = tuple(int(seed) for seed in seeds)
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError('seeds must be a non-empty collection of distinct integers')

    kept = np.flatnonzero(mask)
    if kept.size == 0:
        raise ValueError('No gene passed the training-fold expression QC')
    enzymes = _checked_names(enzyme_names, 'enzyme_names')
    lookup = {name: position for position, name in enumerate(names.tolist())}
    unknown = [name for name in enzymes.tolist() if name not in lookup]
    if unknown:
        raise ValueError(f'{len(unknown)} enzyme_names are absent from gene_names'
                         f' (e.g. {unknown[:5]})')
    enzyme_columns = np.array([lookup[name] for name in enzymes.tolist()], dtype=np.int64)
    is_enzyme = np.isin(kept, enzyme_columns)
    enzyme_positions = np.flatnonzero(is_enzyme).astype(np.int64)
    if enzyme_positions.size == 0:
        raise ValueError('No annotated enzyme gene survived the training-fold expression QC')

    mean_bin, mean_edges = _quantile_bins(statistics['train_mean'][kept], bins)
    sd_bin, sd_edges = _quantile_bins(statistics['train_sd'][kept], bins)
    cell = mean_bin * bins + sd_bin
    # Stable name order makes every per-cell candidate pool independent of the
    # incoming column order, so a permuted input yields the same gene names.
    name_order = np.argsort(names[kept], kind='stable')
    ordered_cell = cell[name_order]
    ordered_enzyme = is_enzyme[name_order]

    universes = {'full': np.arange(kept.size, dtype=np.int64), 'enzyme': enzyme_positions}
    drawn = {seed: [] for seed in seed_list}
    cell_counts = []
    for mean_index in range(bins):
        for sd_index in range(bins):
            selector = ordered_cell == mean_index * bins + sd_index
            candidates = name_order[selector]
            needed = int(np.count_nonzero(ordered_enzyme[selector]))
            cell_counts.append({'mean_bin': mean_index, 'sd_bin': sd_index,
                                'candidates': int(candidates.size), 'enzyme': needed})
            if needed == 0:
                continue
            if candidates.size < needed:
                raise ValueError(f'Cell ({mean_index}, {sd_index}) holds {candidates.size}'
                                 f' candidates but {needed} enzyme genes')
            for seed in seed_list:
                # Seeding per cell keeps a cell's draw independent of other cells.
                rng = np.random.default_rng([seed, mean_index, sd_index])
                picked = rng.choice(candidates.size, size=needed, replace=False)
                drawn[seed].append(candidates[np.sort(picked)])
    for seed in seed_list:
        control = np.sort(np.concatenate(drawn[seed])).astype(np.int64)
        if len(np.unique(control)) != len(control):
            raise ValueError(f'Matched random control for seed {seed} drew a gene twice')
        universes[f'random_{seed}'] = control

    kept_names = names[kept]
    enzyme_set = set(enzyme_positions.tolist())
    overlap = {key: int(sum(1 for position in value.tolist() if position in enzyme_set))
               for key, value in universes.items() if key.startswith('random_')}
    metadata = {
        'training_statistics_only': True,
        'labels_or_evaluation_rows_used': False,
        'inputs': 'gene names, QC keep mask and pre-filter ln(1+TPM) mean/SD taken from the'
                  ' T preprocessor fitted on this training partition only',
        'position_space': 'indices into the QC-kept expression matrix'
                          ' (FeatureTransform("T").transform output), not original columns',
        'predictor_total': int(total),
        'qc_total': int(kept.size),
        'enzyme_annotated_total': int(enzymes.size),
        'enzyme_after_qc': int(enzyme_positions.size),
        'enzyme_annotated_not_expressed': int(enzymes.size - enzyme_positions.size),
        'bins': bins,
        'mean_bin_edges': [float(edge) for edge in mean_edges],
        'sd_bin_edges': [float(edge) for edge in sd_edges],
        'bin_counts': cell_counts,
        'random_seeds': list(seed_list),
        'random_overlap_with_enzyme': overlap,
        'random_overlap_fraction': {key: float(value) / float(enzyme_positions.size)
                                    for key, value in overlap.items()},
        'universe_sizes': {key: int(value.size) for key, value in universes.items()},
        'universe_gene_names': {key: kept_names[value].tolist()
                                for key, value in universes.items()},
        'sampling': 'per (mean-quantile, SD-quantile) cell: candidates sorted by gene name,'
                    ' drawn without replacement with rng seeded by [seed, mean_bin, sd_bin];'
                    ' the pool is every QC-passing gene in the cell and may include enzyme'
                    ' genes, so controls are matched on count and expression, not on absence'
                    ' of annotation. Seeds are fixed in advance, never chosen by any score.',
    }
    return universes, metadata
