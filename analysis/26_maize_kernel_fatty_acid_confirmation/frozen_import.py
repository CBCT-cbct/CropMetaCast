"""frozen_import.py -- compile selected top-level definitions of an existing source file unchanged.

Only the named function/class/assignment nodes are taken from the file's syntax tree and executed in a
fresh module namespace (with explicitly injected globals); no other top-level code of the source runs.
The file's SHA-256 and a hash of the extracted syntax tree are recorded for provenance.
"""
import ast
import hashlib
import sys
import types
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def extract(module_name, path, names, env=None):
    path = Path(path)
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(path))
    selected, found = [], set()
    for node in tree.body:
        node_names = []
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            node_names = [node.name]
        elif isinstance(node, ast.Assign):
            node_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if set(node_names) & set(names):
            if not set(node_names).issubset(set(names)):
                raise ValueError("cannot extract part of a multi-target assignment")
            selected.append(node)
            found.update(node_names)
    if found != set(names):
        raise ValueError(f"missing definitions in {path}: {sorted(set(names) - found)}")
    mod = types.ModuleType(module_name)
    if env:
        mod.__dict__.update(env)
    sys.modules[module_name] = mod
    body = ast.Module(body=selected, type_ignores=[])
    exec(compile(body, str(path), "exec"), mod.__dict__)
    mod.__provenance__ = dict(path=str(path), sha256=sha256(path), definitions=sorted(names),
                              extracted_ast_sha256=hashlib.sha256(ast.dump(body, include_attributes=False).encode()).hexdigest())
    return mod
