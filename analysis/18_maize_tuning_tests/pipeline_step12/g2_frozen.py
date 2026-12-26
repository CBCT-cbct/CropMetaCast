"""Portable, side-effect-free access to locked step4/8 baseline functions.

Function/class AST nodes are compiled unchanged from their original source files.
Only data/path/runtime globals are injected. No historical module top-level code
is imported, and no historical output directory is written.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import nnls


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class FrozenRuntime:
    """Read original functions while recording original-file and node hashes."""

    def __init__(self, project, data):
        self.project, self.data = Path(project), Path(data)
        self.sources, self.inputs = {}, {}
        protocol = self.data / 'meta/step12/protocol_step12.json'
        self.protocol = json.loads(protocol.read_text(encoding='utf-8-sig'))
        self.expected = {}
        for item in self.protocol['inputs']:
            original = item['path'].replace('\\', '/')
            if original.startswith('data/cubic/'):
                local = self.data / original.split('data/cubic/', 1)[1]
            elif original.startswith('maize_project/'):
                local = self.project / original.split('maize_project/', 1)[1]
            else:
                continue
            self.expected[str(local.resolve())] = item
        self.observe(protocol)

    def observe(self, path):
        path = Path(path).resolve()
        key = str(path)
        if key not in self.inputs:
            digest = sha256(path)
            expected = self.expected.get(key)
            if expected and digest != expected['sha256']:
                raise RuntimeError('Locked input hash mismatch: ' + key)
            self.inputs[key] = dict(path=key, bytes=path.stat().st_size,
                                    sha256=digest, protocol_match=True if expected else None)
        return path

    def read_csv(self, path, **kw):
        return pd.read_csv(self.observe(path), **kw)

    def read_json(self, path):
        return json.loads(self.observe(path).read_text(encoding='utf-8-sig'))

    def load_npz(self, path):
        with np.load(self.observe(path), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def extract(self, name, path, names, env=None):
        path = self.observe(path)
        source = path.read_text(encoding='utf-8-sig')
        tree = ast.parse(source, filename=str(path))
        selected = []
        found = set()
        for node in tree.body:
            node_names = []
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                node_names = [node.name]
            elif isinstance(node, ast.Assign):
                node_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if set(node_names) & set(names):
                if not set(node_names).issubset(set(names)):
                    raise ValueError('Cannot extract partial multi-target assignment')
                selected.append(node)
                found.update(node_names)
        if found != set(names):
            raise ValueError(f'Missing locked definitions in {path}: {set(names) - found}')
        mod = types.ModuleType(name)
        mod.__dict__.update(dict(np=np, pd=pd, Path=Path, os=os, json=json,
                                 eigh=eigh, nnls=nnls, dataclass=dataclass))
        if env:
            mod.__dict__.update(env)
        sys.modules[name] = mod
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), mod.__dict__)
        self.sources[name] = dict(path=str(path), sha256=sha256(path), definitions=list(names),
            extracted_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=selected, type_ignores=[]),
                include_attributes=False).encode()).hexdigest(), method='unchanged AST nodes; globals injected')
        return mod

    def build(self):
        p, d = self.project, self.data
        core = self.extract('g2_kernel_core', p/'kernel_ridge_core.py',
                            ['CenterScale', 'center_trace', 'masked_ridge'])
        transform = self.extract('g2_transform', p/'modeling.py', ['FeatureTransform'])
        config = self.read_json(p/'configs/sucrose_full_kernel_v1.json')
        self.cc = self.extract('g2_cc', d/'meta/cubic_core.py',
            ['make_partitions', 'fold_vector', 'order_basis', 'order_residual_labels', 'block_kernel'],
            dict(center_trace=core.center_trace, masked_ridge=core.masked_ridge))
        self.cc.center_trace, self.cc.masked_ridge = core.center_trace, core.masked_ridge
        self.cc.FeatureTransform = transform.FeatureTransform
        self.cc.ALPHAS = [float(v) for v in config['ridge_alpha_per_training_sample']]
        self.cc.BINS = config['random_matching_bins']
        self.r4 = self.extract('g2_r4', d/'meta/step4/leaf_tuning_common.py',
            ['CUBIC_NAME', 'FINE_ALPHAS', 'cubic', 'labels', 'fold_data', 'prep_T',
             'extended', 'grm_all', 'extended_fold'],
            dict(cc=self.cc, _cache={}, R4DIR=str(d/'meta/step4')))
        self.r4.TAU = self.read_json(d/'meta/step4/relatedness_threshold.json')['tau_genetic_exclusion']
        z = self.load_npz(d/'results/cubic_T_log1pTPM_390lines.npz')
        a = self.read_csv(d/'results/analysis_set_and_frozen_scores.csv')
        ids = z['ids'].astype(str)
        assert np.array_equal(ids, a.line.astype(str).to_numpy())
        met = self.read_csv(d/'meta/step3/cubic_leaf_metabolome85_log2.csv').set_index('genotype').loc[ids]
        mapping = self.read_csv(d/'meta/step3/metabolite_mapping_widiv26_cubic85.csv')
        usable = mapping[(mapping.status == 'matched') & (mapping.cubic_missing_frac_1379 < .5)]
        Y = met[usable.cubic_metabolite.tolist()].copy()
        Y.columns = usable.widiv_metabolite.tolist()
        parts = {s: self.cc.make_partitions(len(ids), 20261008,
                  groups=None if s == 'random' else a.ward25.to_numpy()) for s in ('random', 'genetic')}
        for scheme, part in parts.items():
            assert np.array_equal(self.cc.fold_vector(part, len(ids)), a[f'fold_{scheme}'].to_numpy())
        cu = dict(ids=ids, co=types.SimpleNamespace(T=z['T'].astype(np.float64),
                  gene_names=z['gene_names'].astype(str)), Y=Y, Y85=met.drop(columns=['sample_no']),
                  order=a.sample_no.to_numpy(dtype=np.float64), parts=parts)
        assert np.nanmax(np.abs(met.Sucrose.to_numpy() - a.log2_sucrose.to_numpy())) < 1e-6
        ext = self.read_csv(d/'meta/step4/extended_lines_989.csv')
        K = np.load(self.observe(d/'meta/step4/grm_1379.npy')).astype(np.float64)
        all_ids = self.read_csv(d/'meta/step4/grm_1379_ids.txt', header=None)[0].astype(str).to_numpy()
        assert np.array_equal(ids, all_ids[:len(ids)])
        assert np.array_equal(ext.line.astype(str).to_numpy(), all_ids[len(ids):])
        self.r4._cache.update(cu=cu, ext=ext, grm=(all_ids, K))
        targets = ['D-glucose', 'Fructose']
        self.lc = self.extract('g2_lc', p/'reports/step8_20261023/learning_curve/scripts/lc_core.py',
            ['ridge_multi', 'label_matrix', 'grm_kernels', 't_kernels', 'fit_nested'],
            dict(cc=self.cc, r4=self.r4, TARGETS=targets,
                 r6=types.SimpleNamespace(labels6=self.r4.labels)))
        self.stack = self.extract('g2_leaf_stack', p/'reports/step4_20261009/final/r4_stack.py',
            ['fold_matrices', 'nnls_intercept', 'stack'], dict(r4=self.r4))
        setup = p/'reports/step8_20261023/kernel/setup'
        label = self.extract('g2_kernel_labels', p/'reports/step8_20261023/kernel/scripts/kernel_labels.py',
                             ['labels'], dict(cc=self.cc))
        self.km = self.extract('g2_kernel_models', p/'reports/step8_20261023/kernel/scripts/kernel_models.py',
            ['H_GRID', 'G_ALPHAS', 'T_ALPHAS', 'ridge_multi', 'g_kernels', 'nnls_stack', 'fit_g',
             'make_inner_positions', 'filter_outer', 'standard_rows'],
            dict(cc=self.cc, r4=self.r4, log=lambda message: print(message, flush=True)))
        self.km.labels = label.labels
        self.kernel = self.load_npz(setup/'kernel_data.npz')
        self.kernel['K'] = np.load(self.observe(setup/'grm_kernel.npy'), mmap_mode='r')
        self.kernel_parts = {}
        for scheme in ('random', 'genetic'):
            doc = self.read_json(setup/f'partitions_kernel_{scheme}.json')
            assert np.array_equal(np.asarray(doc['ids']).astype(str), self.kernel['ids'].astype(str))
            self.kernel_parts[scheme] = [dict(outer=v['outer'], train=np.asarray(v['train'], int),
                test=np.asarray(v['test'], int), inner=[(np.asarray(a, int), np.asarray(b, int))
                for a, b in v['inner']]) for v in doc['partitions']]
        return self

    def manifest(self):
        return dict(sources=self.sources, inputs=list(self.inputs.values()),
                    note='Locked functions compiled unchanged. Data adapter reproduces raw row order; no new 7x6 filtering is applied in G2.')
