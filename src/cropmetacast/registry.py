"""Offline, hash-pinned model cards. No uploaded Python code is executed."""
from __future__ import annotations
import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .config import REGISTRY_DIR, resolve, card_file


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def list_cards():
    index = json.loads((REGISTRY_DIR / "index_maize.json").read_text(encoding="utf-8"))
    return [json.loads(card_file(m["card_path"]).read_text(encoding="utf-8"))
            for m in index["models"]]


def get_card(model_id):
    for card in list_cards():
        if card["id"] == model_id:
            return card
    raise ValueError("Model not in the model index: " + str(model_id))


@lru_cache(maxsize=256)
def _checked(path, expected, size, mtime_ns):
    if sha256(path) != expected:
        raise ValueError("SHA256 mismatch for model dependency file: " + path)


def verify_dependencies(card):
    if "bundle_path" in card:
        pinned = {str(Path(item["path"])): item["sha256"] for item in card["dependencies"]}
        if pinned.get(str(Path(card["bundle_path"]))) != card["bundle_sha256"]:
            raise ValueError("Main model file not listed in model card SHA256 dependencies.")
        for field in ("source_card", "shared_T_path", "shared_G_path"):
            if field in card and str(Path(card[field])) not in pinned:
                raise ValueError("Model shared dependency missing SHA256: " + field)
    for item in card["dependencies"]:
        path = resolve(item["path"])
        stat = path.stat()
        _checked(str(path), item["sha256"], stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=4)
def _shared(path):
    # The historical leaf Gp stores ids_all as object dtype. Trust that exact
    # immutable byte sequence only; a newly registered card cannot authorize
    # arbitrary pickle execution merely by supplying its own hash.
    with np.load(path, allow_pickle=False) as data:
        result = {}
        for key in data.files:
            try:
                result[key] = data[key]
            except ValueError:
                if key != "ids_all" or sha256(path) != "3f3a20330793fce79ef4a24c193122b6b6bcfcf00a54672a61b3b2a5bc74e8cd":
                    raise ValueError("Reject NPZ object arrays not included in the fixed allowlist.")
                with np.load(path, allow_pickle=True) as trusted:
                    result[key] = trusted[key]
        return result


def load_bundle(card_or_id):
    card = get_card(card_or_id) if isinstance(card_or_id, str) else card_or_id
    verify_dependencies(card)
    with np.load(resolve(card["bundle_path"]), allow_pickle=False) as data:
        model = {k: data[k] for k in data.files}
    if card["bundle_type"] in ("kernel", "kernel_fe"):
        source = json.loads(resolve(card["source_card"]).read_text(encoding="utf-8"))
        return dict(model=model, shared=_shared(str(resolve(card["shared_G_path"]))), card=source)
    model["T"] = _shared(str(resolve(card["shared_T_path"])))
    model["Gp"] = _shared(str(resolve(card["shared_G_path"])))
    model["meta"] = json.loads(resolve(card["source_card"]).read_text(encoding="utf-8"))
    return model


def register_bundle(card_path, registry_dir=None):
    """Add a reviewed JSON card for a supported, existing parameter file to the model index."""
    import jsonschema
    dest = Path(registry_dir) if registry_dir is not None else REGISTRY_DIR
    card = json.loads(Path(card_path).read_text(encoding="utf-8-sig"))
    schema = json.loads((REGISTRY_DIR / "model_card.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(card, schema)
    if not all(c.isalnum() or c in "_-" for c in card["id"]):
        raise ValueError("Model ID only allows letters, digits, underscores and hyphens.")
    verify_dependencies(card)
    index_path = dest / "index_maize.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else dict(schema_version="1.0", models=[])
    if any(m["id"] == card["id"] for m in index["models"]):
        raise ValueError("Model ID is already in the model index.")
    (dest / "cards" / "maize").mkdir(parents=True, exist_ok=True)
    relative = f"cards/maize/{card['id']}.json"
    (dest / relative).write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    index["models"].append(dict(id=card["id"], card_path=relative,
                               bundle_sha256=card["bundle_sha256"], bundle_type=card["bundle_type"]))
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(status="OK", model_id=card["id"], message="Model card and the checksums of all its files verified; card added to the model index.")
