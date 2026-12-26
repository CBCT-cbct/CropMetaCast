"""rice_bundle_verification.py -- how every staged rice bundle was verified (one row per card).

Inputs: the staging summary of rice_stage_release.py and, for Rice210, the checks of the LIN-G+T / genotype-only
re-export (rice210_export_check.py with --grid v1.0 against the released export). Each card gets one of:
  - re-exported with the corrected grids (new bundle); the v1.0 re-export of the same target is array-identical
    to the released bundle;
  - v1.0 re-export array-identical to the released bundle; corrected final fit and interval unchanged, release kept;
  - not re-exported: corrected final fit and interval identical to v1.0 value by value, release kept;
  - rebuilt with the released builder (rice_production_cards.py) from the corrected selection: identical to the
    released bundle (release kept) or changed (new bundle);
  - genotype-only fallback rebuilt from the refitted parameters: identical (release kept) or changed (new bundle);
  - fallback card removed (staged main model is genotype-only).
Usage:
  python rice_bundle_verification.py --staging-summary DS_staging_summary.csv [...] [--v10-bundles PREFIX_bundles.csv
      --v10-fallback PREFIX_fallback.csv] --dest DS_bundle_verification.csv
"""
from __future__ import annotations

import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-summary", nargs="+", required=True)
    ap.add_argument("--v10-bundles")
    ap.add_argument("--v10-fallback")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--lingt-folder-labels", default="按 v1.1 重导出",
                    help="'|'-separated description of each --lingt-models folder of the staging run (re-export folders)")
    a = ap.parse_args()
    s = pd.concat([pd.read_csv(f) for f in a.staging_summary], ignore_index=True)
    v10 = {}
    if a.v10_bundles:
        b = pd.read_csv(a.v10_bundles)
        b = b[~b.file.str.startswith("references")]
        for f, r in zip(b.file, b.itertuples()):
            t = os.path.basename(f)[:-4].split("__", 1)[1]
            numeric_same = (float(r.max_abs_diff) == 0.0 and int(r.n_arrays_not_identical) == 0
                            and int(r.non_numeric_differences) == 0)
            v10[t] = (numeric_same, float(r.max_abs_diff), int(r.dtype_or_shape_differences))
    v10fb = {}
    if a.v10_fallback:
        f = pd.read_csv(a.v10_fallback)
        v10fb = {str(t): (bool(r.delta_equal), float(r.alpha_max_abs_diff), float(r.beta0_abs_diff))
                 for t, r in zip(f.target, f.itertuples())}
    rows = []
    for r in s.itertuples():
        t = str(r.target)
        fam = r.family_staged if isinstance(r.family_staged, str) else ""
        changed = bool(r.bundle_changed) if not pd.isna(r.bundle_changed) else None
        src = r.candidate_source if isinstance(getattr(r, "candidate_source", None), str) else ""
        role = "G-only 后备" if r.kind == "fallback" else "主模型"
        v10_text, v10_diff = None, None
        if str(r.status).startswith("removed"):
            how, action = "主模型改为只用基因型的模型族，后备卡删除", "删除"
        elif r.kind == "fallback":
            if src.startswith("released"):
                how = "v1.1 重拟合与 v1.0 重拟合逐位相同（网格扩展不影响该后备模型），保留发布包"
            else:
                how = "v1.1 重拟合的 REML δ 改变，按新参数生成新包"
            action = "暂存新包" if changed else "保留发布包"
            if t in v10fb:
                v10_text = ("v1.0 重拟合与发布参数：δ 相同" if v10fb[t][0] else "v1.0 重拟合与发布参数：δ 差 1 ulp")
                v10_diff = v10fb[t][1]
        elif fam == "LIN-GT":
            labels = a.lingt_folder_labels.split("|")
            idx = int(src.rsplit("_", 1)[-1]) if isinstance(src, str) and src.startswith("lingt_folder_") else len(labels)
            if idx < len(labels):
                how = (f"{labels[idx]}；数值数组改变，暂存新包" if changed
                       else f"{labels[idx]}；数值数组与发布包相同，保留发布包")
            else:
                how = "未重导出（使用发布包）"
            action = "暂存新包" if changed else "保留发布包"
            if t in v10:
                v10_text = ("v1.0 重导出与发布包数值数组逐位一致（仅文本标签 export_format 不同）" if v10[t][0]
                            else "v1.0 重导出与发布包数值数组不同")
                v10_diff = v10[t][1]
        else:
            how = ("发布构建器按 v1.1 选择重建；与发布包逐数组一致，保留发布包" if not changed
                   else "发布构建器按 v1.1 选择重建；内容改变，暂存新包")
            action = "保留发布包" if not changed else "暂存新包"
        rows.append({"模型卡ID": r.card_id, "目标": t, "角色": role, "模型族（暂存）": fam or None,
                     "模型族改变": (fam != r.family_release) if isinstance(r.family_release, str) and fam else None,
                     "最终模型改变": r.final_model_changed if r.kind == "main" else None,
                     "模型包处理": action, "核对方式": how, "v1.0 重放核对": v10_text, "v1.0 重放与发布最大差": v10_diff})
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    out.to_csv(a.dest, index=False, encoding="utf-8-sig")
    print(out.groupby(["角色", "模型包处理", "核对方式"]).size().to_string())
    print(out.groupby(["角色", "v1.0 重放核对"]).size().to_string())


if __name__ == "__main__":
    main()
