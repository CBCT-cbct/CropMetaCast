"""build_change_list.py -- one table of every production model whose parameters or card metrics change
between the initial development cards (3,281 models) and the corrected staging set.

Inputs (all optional except --release-root and --dest; a missing source is reported and skipped):
  --release-root     released model tree (registry/cards/<crop>/*.json; canola bundle metadata *.npz.json)
  --canola-dir       per dataset: <ds>_model_changes.csv and v1_1/<ds>_production_metrics.csv (release_* columns)
  --kernel-summary   maize_kernel_staging_summary.csv of the final kernel staging set (release vs staged)
  --leaf-summary     maize_leaf_staging_summary.csv of the leaf staging set
  --rice-dir         folder(s) with model_changes_<ds>.csv of the corrected rice run (v1_0 = release run)
  --rice-datasets    comma-separated rice datasets to include
  --fallback-metrics G-only fallback metrics (Rice210), corrected grids
  --pending-reexport optional CSV (card_id) of models whose bundles still need the corrected re-export
  --canola-metrics-subdir  subfolder of --canola-dir holding <ds>_production_metrics.csv (default v1_1)
  --grid-names       DATASET=NAME,... internal name of the final grid configuration of each dataset (one
                     column of the output)
  --grid-table       CSV of grid changes (dataset, family, parameter, grid_v1_0, grid_final, internal_names,
                     rule): appended as rows with model role "网格"
Output: one CSV (UTF-8 with BOM, Chinese headers), one row per changed model.
A model is listed when its family or a hyperparameter changes, or when any card metric (r, R2 per partition,
q90, coverage) changes by more than --tol (absolute; relative for q90).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

STEP = {
    1: "步骤1 确定性重训：修正随机种子后重跑嵌套选择，发布结果原本不可复现",
    2: "步骤2 脂肪酸确认：在新外层折上确认后采纳",
    3: "步骤3 网格扩展：第一轮在边界命中处外扩≥2步（内部 v1.1），第二轮按预测变化规则对真实边界再外扩（内部 v1.2a/v1.2b），完整重跑嵌套选择",
    4: "步骤4 G-only 后备模型：补算自身嵌套交叉验证指标（发布卡无指标）",
}
COLS = ["数据集", "模型卡ID", "目标", "模型角色", "原模型族", "新模型族", "原超参数", "新超参数",
        "原随机r", "新随机r", "原随机R2", "新随机R2", "原亲缘r", "新亲缘r", "原亲缘R2", "新亲缘R2",
        "原q90", "新q90", "原覆盖率", "新覆盖率", "模型族变化", "最终模型参数变化", "变更步骤", "变更原因",
        "部署状态", "最终网格（内部名称）", "备注"]


def jdump(d):
    return json.dumps(d, ensure_ascii=False, sort_keys=True) if d is not None else ""


def top_scalars(d):
    return {k: v for k, v in d.items() if k != "family" and not isinstance(v, (dict, list))}


def changed_metrics(row, tol):
    for a, b in (("原随机r", "新随机r"), ("原随机R2", "新随机R2"), ("原亲缘r", "新亲缘r"), ("原亲缘R2", "新亲缘R2"),
                 ("原覆盖率", "新覆盖率")):
        x, y = row.get(a), row.get(b)
        if pd.isna(x) and pd.isna(y):
            continue
        if pd.isna(x) or pd.isna(y) or abs(float(x) - float(y)) > tol:
            return True
    x, y = row.get("原q90"), row.get("新q90")
    if not (pd.isna(x) and pd.isna(y)):
        if pd.isna(x) or pd.isna(y) or abs(float(x) - float(y)) > tol * max(1.0, abs(float(x))):
            return True
    return False


def canola_rows(a, cards):
    out = []
    for ds in ("RIPR_leaf", "IPK"):
        chg_path = os.path.join(a.canola_dir, f"{ds}_model_changes.csv")
        met_path = os.path.join(a.canola_dir, a.canola_metrics_subdir, f"{ds}_production_metrics.csv")
        if not (os.path.exists(chg_path) and os.path.exists(met_path)):
            print(f"skip {ds}: missing inputs")
            continue
        chg = pd.read_csv(chg_path).set_index("target")
        met = pd.read_csv(met_path)
        for _, m in met.iterrows():
            t = m.target
            card_id = cards[(ds, t)]
            c = chg.loc[t]
            if ds == "RIPR_leaf":
                meta = json.load(open(os.path.join(a.release_root, "models", "canola", "RIPR_leaf",
                                                   f"RIPR_{t}.npz.json"), encoding="utf-8"))
                old_hp = top_scalars(meta["scalars"])
                steps = [1, 3]
            else:
                old_hp = json.loads(c.hyperparameters_v1_0)
                steps = [3]
            new_hp = json.loads(c.hyperparameters_v1_1)
            notes = []
            if bool(m.release_no_predictive_signal) != bool(m.no_predictive_signal):
                notes.append(f"无预测信号标记：发布 {bool(m.release_no_predictive_signal)} → 新 {bool(m.no_predictive_signal)}")
            if ds == "RIPR_leaf" and c.family_v1_0 != m.release_family:
                notes.append(f"步骤1 后模型族 {m.release_family} → {c.family_v1_0}")
            out.append({"数据集": ds, "模型卡ID": card_id, "目标": t, "模型角色": "主模型",
                        "原模型族": m.release_family, "新模型族": m.final_family,
                        "原超参数": jdump(old_hp), "新超参数": jdump(new_hp),
                        "原随机r": m.release_random_r, "新随机r": m.random_r,
                        "原随机R2": m.release_random_R2, "新随机R2": m.random_R2,
                        "原亲缘r": m.release_relatedness_r, "新亲缘r": m.relatedness_r,
                        "原亲缘R2": m.release_relatedness_R2, "新亲缘R2": m.relatedness_R2,
                        "原q90": m.release_q90, "新q90": m.q90, "原覆盖率": m.release_coverage, "新覆盖率": m.coverage,
                        "模型族变化": m.release_family != m.final_family,
                        "最终模型参数变化": (m.release_family != m.final_family) or (old_hp != new_hp),
                        "_steps": steps, "部署状态": "已暂存（模型包与模型卡）", "备注": "；".join(notes)})
    return out


def kernel_rows(a):
    if not a.kernel_summary or not os.path.exists(a.kernel_summary):
        print("skip maize kernel: missing summary")
        return []
    s = pd.read_csv(a.kernel_summary)
    out = []
    for _, m in s.iterrows():
        adopted = not str(m.source).startswith("v1.")
        old_hp = dict(alpha=json.loads(m.alpha_release), rkhs_h=float(m.rkhs_h_release))
        new_hp = dict(alpha=json.loads(m.alpha_staged), rkhs_h=float(m.rkhs_h_staged))
        new_family = "G_stack"
        note = ""
        if adopted:
            new_family = "G_stack_FE（L2 标签）" if "G_stack_FE" in m.source else "G_stack（L2 标签）"
            note = m.source
        out.append({"数据集": "CUBIC_kernel", "模型卡ID": m.card_id, "目标": m.target, "模型角色": "主模型",
                    "原模型族": "G_stack", "新模型族": new_family, "原超参数": jdump(old_hp), "新超参数": jdump(new_hp),
                    "原随机r": m.random_r_release, "新随机r": m.random_r_staged,
                    "原随机R2": m.random_R2_release, "新随机R2": m.random_R2_staged,
                    "原亲缘r": np.nan, "新亲缘r": np.nan,
                    "原亲缘R2": m.genetic_R2_release, "新亲缘R2": m.genetic_R2_staged,
                    "原q90": m.q90_release, "新q90": m.q90_staged, "原覆盖率": m.coverage_release, "新覆盖率": m.coverage_staged,
                    "模型族变化": adopted, "最终模型参数变化": adopted or (old_hp != new_hp),
                    "_steps": [2] if adopted else [3], "部署状态": "已暂存（模型包与模型卡）", "备注": note})
    return out


def leaf_rows(a):
    if not a.leaf_summary or not os.path.exists(a.leaf_summary):
        print("skip maize leaf: missing summary")
        return []
    s = pd.read_csv(a.leaf_summary)
    out = []
    for _, m in s.iterrows():
        gt = m.family.endswith("_GT")
        keys = ("alpha_T", "alpha_G4", "alpha_G5", "h_G5") if gt else ("alpha_T",)
        old_hp = {k: float(m[f"{k}_v1_0"]) for k in keys}
        new_hp = {k: float(m[f"{k}_v1_1"]) for k in keys}
        if gt:
            old_hp["weights"] = json.loads(m.weights_v1_0)
            new_hp["weights"] = json.loads(m.weights_v1_1)
        note = "" if m.deployment_changed else "部署模型未变（沿用发布模型包），仅嵌套交叉验证指标变化"
        if m.deployment_changed and not gt and old_hp == new_hp:
            note = "与 G+T 模型共用模型包；T-only 部分参数未变"
        out.append({"数据集": "CUBIC_leaf", "模型卡ID": m.card_id, "目标": m.target,
                    "模型角色": "默认 G+T 模型" if gt else "T-only 后备模型",
                    "原模型族": m.family, "新模型族": m.family, "原超参数": jdump(old_hp), "新超参数": jdump(new_hp),
                    "原随机r": m.random_r_v1_0, "新随机r": m.random_r_v1_1,
                    "原随机R2": m.random_R2_v1_0, "新随机R2": m.random_R2_v1_1,
                    "原亲缘r": np.nan, "新亲缘r": np.nan,
                    "原亲缘R2": m.genetic_R2_v1_0, "新亲缘R2": m.genetic_R2_v1_1,
                    "原q90": m.q90_v1_0, "新q90": m.q90_v1_1, "原覆盖率": m.coverage_v1_0, "新覆盖率": m.coverage_v1_1,
                    "模型族变化": False, "最终模型参数变化": bool(m.deployment_changed) and old_hp != new_hp,
                    "_steps": [3], "部署状态": "已暂存（模型包与模型卡）", "备注": note})
    return out


def rice_rows(a, pending):
    out = []
    if not a.rice_dir:
        return out
    for ds in [d for d in a.rice_datasets.split(",") if d]:
        found = [os.path.join(d, f"model_changes_{ds}.csv") for d in a.rice_dir
                 if os.path.exists(os.path.join(d, f"model_changes_{ds}.csv"))]
        if not found:
            print(f"skip {ds}: no model_changes_{ds}.csv in {a.rice_dir}")
            continue
        path = found[0]
        s = pd.read_csv(path)
        for _, m in s.iterrows():
            card_id = f"{ds}_{m.target}"
            old_hp = json.loads(m.hyperparameters_v1_0) if isinstance(m.hyperparameters_v1_0, str) else None
            new_hp = json.loads(m.hyperparameters_v1_1) if isinstance(m.hyperparameters_v1_1, str) else None
            status = "待按 v1.1 重导出模型包（见偏离说明）" if card_id in pending else "已暂存（模型包与模型卡）"
            out.append({"数据集": ds, "模型卡ID": card_id, "目标": m.target, "模型角色": "主模型",
                        "原模型族": m.family_v1_0, "新模型族": m.family_v1_1, "原超参数": jdump(old_hp), "新超参数": jdump(new_hp),
                        "原随机r": m.r_random_v1_0, "新随机r": m.r_random_v1_1,
                        "原随机R2": m.R2_random_v1_0, "新随机R2": m.R2_random_v1_1,
                        "原亲缘r": m.r_relatedness_v1_0, "新亲缘r": m.r_relatedness_v1_1,
                        "原亲缘R2": m.R2_relatedness_v1_0, "新亲缘R2": m.R2_relatedness_v1_1,
                        "原q90": m.q90_v1_0, "新q90": m.q90_v1_1, "原覆盖率": m.coverage_v1_0, "新覆盖率": m.coverage_v1_1,
                        "模型族变化": m.family_v1_0 != m.family_v1_1,
                        "最终模型参数变化": bool(m.final_model_changed),
                        "_steps": [3], "部署状态": status, "备注": ""})
    return out


def fallback_rows(a, pending):
    if not a.fallback_metrics or not os.path.exists(a.fallback_metrics):
        print("skip G-only fallbacks: missing metrics")
        return []
    s = pd.read_csv(a.fallback_metrics)
    out = []
    for _, m in s.iterrows():
        status = ("待按 v1.1 重导出模型包（见偏离说明）" if m.model_id in pending
                  else "仅更新模型卡指标（模型包沿用发布版）")
        if "has_fallback" in s.columns and not bool(m.has_fallback):
            status = "后备卡删除（最终主模型为只用基因型的 KRR）"
        out.append({"数据集": "Rice210", "模型卡ID": m.model_id, "目标": m.target, "模型角色": "G-only 后备模型",
                    "原模型族": "LIN-G", "新模型族": "LIN-G", "原超参数": "", "新超参数": "",
                    "原随机r": np.nan, "新随机r": m.fallback_r_random, "原随机R2": np.nan, "新随机R2": m.fallback_R2_random,
                    "原亲缘r": np.nan, "新亲缘r": m.fallback_r_relatedness,
                    "原亲缘R2": np.nan, "新亲缘R2": m.fallback_R2_relatedness,
                    "原q90": np.nan, "新q90": m.fallback_q90, "原覆盖率": np.nan, "新覆盖率": m.fallback_coverage,
                    "模型族变化": False, "最终模型参数变化": False, "_steps": [4], "部署状态": status,
                    "备注": f"主模型 {m.main_family}；发布卡无交叉验证指标与区间"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", required=True)
    ap.add_argument("--canola-dir")
    ap.add_argument("--kernel-summary")
    ap.add_argument("--leaf-summary")
    ap.add_argument("--rice-dir", nargs="+", default=[])
    ap.add_argument("--rice-datasets", default="Rice210,HZAU_leaf,HZAU_grain")
    ap.add_argument("--fallback-metrics")
    ap.add_argument("--pending-reexport")
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--canola-metrics-subdir", default="v1_1")
    ap.add_argument("--grid-names", default="")
    ap.add_argument("--grid-table", default=None)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    cards = {}
    for f in glob.glob(os.path.join(a.release_root, "registry", "cards", "canola", "*.json")):
        cj = json.load(open(f, encoding="utf-8"))
        cards[(cj["dataset"], cj["target"])] = cj["id"]
    pending = set()
    if a.pending_reexport and os.path.exists(a.pending_reexport):
        pending = set(pd.read_csv(a.pending_reexport).card_id.astype(str))
    rows = []
    if a.canola_dir:
        rows += canola_rows(a, cards)
    rows += kernel_rows(a) + leaf_rows(a) + rice_rows(a, pending) + fallback_rows(a, pending)
    keep = []
    for r in rows:
        if r["模型族变化"] or r["最终模型参数变化"] or changed_metrics(r, a.tol):
            steps = r.pop("_steps")
            r["变更步骤"] = "+".join(str(s) for s in steps)
            r["变更原因"] = "；".join(STEP[s] for s in steps)
            r["模型族变化"] = "是" if r["模型族变化"] else "否"
            r["最终模型参数变化"] = "是" if r["最终模型参数变化"] else "否"
            keep.append(r)
    names = dict(x.split("=", 1) for x in a.grid_names.split(",") if "=" in x)
    for r in keep:
        r["最终网格（内部名称）"] = names.get(r["数据集"], "")
    if a.grid_table and os.path.exists(a.grid_table):
        for _, g in pd.read_csv(a.grid_table).iterrows():
            keep.append({"数据集": g.dataset, "模型卡ID": "", "目标": f"{g.family} {g.parameter}", "模型角色": "网格",
                         "原超参数": g.grid_v1_0, "新超参数": g.grid_final, "变更步骤": "3", "变更原因": g.rule,
                         "部署状态": "", "最终网格（内部名称）": g.internal_names, "备注": g.get("note", "")})
    out = pd.DataFrame(keep, columns=COLS)
    out.to_csv(a.dest, index=False, encoding="utf-8-sig")
    counts = out.groupby(["数据集", "模型角色"]).size().to_dict()
    print(json.dumps(dict(n_rows=len(out), n_input=len(rows), by_dataset={f"{k[0]}|{k[1]}": v for k, v in counts.items()}),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
