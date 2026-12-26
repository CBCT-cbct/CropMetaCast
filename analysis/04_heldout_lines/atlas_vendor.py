"""Portable bindings to unchanged fixed definitions, without source import side effects.

Only the named constants/functions/classes below execute.  The source snapshots
are copied byte-for-byte; their absolute paths, optional unused model imports and
historical command-line entry points never execute in this analysis.
"""
from __future__ import annotations

import ast
from collections import OrderedDict
import html
from pathlib import Path
import re
from types import ModuleType, SimpleNamespace

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls

SOURCES = Path(__file__).resolve().parent / 'sources'

CORE_CONSTANTS = (
    'SEED', 'DATASETS', 'DS_ID', 'SCHEMES', 'SCHEME_ID', 'N_OUTER', 'N_INNER',
    'WARD_PCS', 'WARD_FOLD_K', 'WARD_BOOT_K', 'B_BOOT', 'FRACS', 'LOG_DELTA',
    'DELTA_EXT_STEPS', 'DELTA_EXT_MAX', 'LOG1P_01',
)
CORE_DEFINITIONS = (
    'rng_for', 'grm', 'ward_clusters', 'make_partitions', 'fold_vector',
    'make_weights', 'feature_fit', 'feature_apply', 'features', 'center_trace',
    'block_kernel', 'KRR', '_argmin_tie_large', 'tune_fraction', 'REMLX',
    'h2_from_fit', 'gblup_fixed', 'nnls_intercept', 'ols_residual_labels',
    'r2', 'wr2', 'pboot', 'holm',
)


def assigned_names(node):
    if not isinstance(node, ast.Assign):
        return set()
    return {n.id for target in node.targets for n in ast.walk(target)
            if isinstance(n, ast.Name)}


def bind(source_name, definitions=(), constants=(), namespace=None):
    """Compile selected original AST nodes, preserving every function body."""
    source = SOURCES / source_name
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    definitions, constants = set(definitions), set(constants)
    selected, found_definitions, found_constants = [], set(), set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definitions:
            selected.append(node)
            found_definitions.add(node.name)
        elif assigned_names(node) & constants:
            selected.append(node)
            found_constants |= assigned_names(node) & constants
    assert found_definitions == definitions, (source_name, definitions-found_definitions)
    assert found_constants == constants, (source_name, constants-found_constants)
    target = {} if namespace is None else namespace
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), target)
    return target


rc = ModuleType('atlas_frozen_cv_core')
rc.__dict__.update(np=np, eigh=eigh, nnls=nnls)
bind('cv_core.py', CORE_DEFINITIONS, CORE_CONSTANTS, rc.__dict__)

rl = ModuleType('atlas_frozen_cv_linear')
rl.__dict__.update(np=np, rc=rc)
bind('cv_linear.py', ('stack',), ('WIDE', 'STACK_MIN_REL_SD'), rl.__dict__)

_modeling = bind('modeling.py', ('FeatureTransform',), namespace=dict(np=np))
FeatureTransform = _modeling['FeatureTransform']

_step4 = bind('leaf_tuning_common.py', constants=('FINE_ALPHAS',), namespace=dict(np=np))
r4 = SimpleNamespace(FINE_ALPHAS=_step4['FINE_ALPHAS'],
                     cc=SimpleNamespace(FeatureTransform=FeatureTransform))

_segment_ext = bind('segment_part_a.py', ('TrainingGRM',),
            namespace=dict(np=np, rc=rc, OrderedDict=OrderedDict))
TrainingGRM = _segment_ext['TrainingGRM']

# Outcome-independent P3 classification, copied as unchanged source definitions.
BIOLOGY_CONSTANTS = ('CLASSES', 'AMINO', 'SUGAR', 'LIPID', 'SECONDARY', 'NUCLEO', 'TCA')
_network = bind('build_pathway_network.py',
                ('strip_tags_entities_lower', 'finalize_norm', 'normalize'),
                namespace=dict(re=re))
_biology = bind('atlas_biology.py', ('norm', 'classify'), BIOLOGY_CONSTANTS,
                namespace=dict(re=re, html=html,
                               bn=SimpleNamespace(normalize=_network['normalize'])))
norm, classify = _biology['norm'], _biology['classify']
CLASSES, TCA = _biology['CLASSES'], _biology['TCA']
