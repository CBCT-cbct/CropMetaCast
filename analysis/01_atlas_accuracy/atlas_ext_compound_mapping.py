"""Local compound identity/P3b bindings; gene crosswalk eligibility stays separate.

The nested identity mapper and taxonomy loop are bound from unchanged source
snapshots.  Taxonomy reference paths alone change to inputs/corncyc.  No pathway
genes, reaction membership or species crosswalk is inferred here.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pandas as pd

from atlas_common import ROOT, extract, read
from atlas_vendor import norm

SOURCES = ROOT / 'out/vendor/sources'
_CACHE = {}


def _definitions(path):
    return ast.parse(path.read_text(encoding='utf-8-sig'))


def _identity_mapper(compounds, oldmap, bn):
    tree = _definitions(SOURCES / 'atlas_biology.py')
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    selected = []
    for node in main.body:
        if isinstance(node, ast.Assign):
            names = {item.id for target in node.targets for item in ast.walk(target) if isinstance(item, ast.Name)}
            if names & {'aliases', 'lookup'}:
                selected.append(node)
        elif isinstance(node, ast.For):
            # The two original loops expand locked aliases and the exact synonym lookup.
            if isinstance(node.target, ast.Name) and node.target.id == 'k':
                selected.append(node)
            elif (isinstance(node.target, ast.Tuple)
                  and [item.id for item in node.target.elts if isinstance(item, ast.Name)] == ['cid', 'd']):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == 'mapping':
            selected.append(node)
    assert sum(isinstance(node, ast.FunctionDef) for node in selected) == 1
    assert sum(isinstance(node, ast.For) for node in selected) == 2
    namespace = dict(compounds=compounds, oldmap=oldmap, bn=bn, norm=norm,
                     re=re, defaultdict=defaultdict)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCES / 'atlas_biology.py'), 'exec'), namespace)
    return namespace['mapping']


class _ReferencePathAdapter(ast.NodeTransformer):
    """Only transplant the one local taxonomy reference path."""
    def visit_Name(self, node):
        if node.id == 'OUT':
            return ast.copy_location(ast.Name(id='REFERENCE', ctx=node.ctx), node)
        return node

    def visit_Constant(self, node):
        if node.value == 'ref/public_classyfire':
            return ast.copy_location(ast.Constant(value='public_classyfire'), node)
        return node


def _taxonomy_mapper(compounds, pubchem_keys, bn, classyfire_directory):
    tree = _definitions(SOURCES / 'atlas_lock_original.py')
    finalize = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'finalize_taxonomy')
    original = next(node for node in finalize.body if isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name) and node.target.id == 'r')
    # All original matching/unanimity decisions execute unchanged.  A wrapper
    # provides a single identity row instead of loading a study result table.
    wrapper = ast.parse('def taxonomy(r):\n    records = []\n    return records[0]\n').body[0]
    adapter = _ReferencePathAdapter()
    body = [adapter.visit(node) for node in original.body]
    wrapper.body[1:1] = body
    unit = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    namespace = dict(compounds=compounds, pubchem_keys=pubchem_keys, bn=bn,
                     re=re, read=read, REFERENCE=classyfire_directory.parent)
    assert classyfire_directory.name == 'public_classyfire'
    exec(compile(unit, str(SOURCES / 'atlas_lock_original.py'), 'exec'), namespace)
    return namespace['taxonomy']


def _context(references=None):
    if references is None:
        folder = ROOT / 'inputs/corncyc'
        references = dict(compounds=folder / 'compounds.dat',
                          mapping=folder / 'compound_mapping.csv',
                          pubchem=folder / 'public_pubchem_keys.json',
                          classyfire=folder / 'public_classyfire')
    references = {name: Path(value) for name, value in references.items()}
    key = tuple(sorted((name, str(value.resolve())) for name, value in references.items()))
    if key not in _CACHE:
        namespace = dict(re=re)
        extract(SOURCES / 'build_pathway_network.py',
                ['parse_biocyc_dat', 'clean_ref', 'acid_base_variants'], namespace)
        bn = SimpleNamespace(**{name: namespace[name] for name in
                               ('parse_biocyc_dat', 'clean_ref', 'acid_base_variants')})
        compounds = bn.parse_biocyc_dat(references['compounds'])
        old = pd.read_csv(references['mapping']).fillna('')
        oldmap = {norm(row.cubic_name): row for row in old.itertuples()}
        _CACHE[key] = (
            _identity_mapper(compounds, oldmap, bn),
            _taxonomy_mapper(compounds, read(references['pubchem']), bn,
                             references['classyfire']),
        )
    return _CACHE[key]


def map_compound(name, references=None):
    """Return local structure identity and exact inherited ClassyFire decisions."""
    mapping, taxonomy = _context(references)
    ids, status, note = mapping(name)
    identities = ';'.join(sorted(ids))
    row = SimpleNamespace(dataset=None, compound_id=None,
                          corncyc_compound_ids=identities)
    fields = taxonomy(row)
    fields.pop('dataset')
    fields.pop('compound_id')
    return dict(corncyc_compound_ids=identities, status=status, note=note, **fields)
