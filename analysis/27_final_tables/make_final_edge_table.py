"""make_final_edge_table.py -- one table of every grid-end selection of the final production runs (final grids),
classified by the second-round rule, from the per-dataset edge-limit summaries.

Usage: python work/make_final_edge_table.py --inputs LABEL=GRID=SUMMARY.csv [...] --dest OUT.csv
LABEL is the dataset label, GRID the internal name of its final grid configuration. Summaries come from
edge_limits_rice.py / edge_limits_canola.py (columns split_type, end, classification, n, ...; only used ends),
leaf_edge_limits.py (kind, split_type, used, ...) and kernel_edge_limits.py (scale, used, ...). Ends are in
value order (ENET: lower = smallest alpha, upper = alpha_max).
2026-12-08 (audit A, decision 4): --plus4 LABEL:FAMILY:PARAMETER[:END] names the grid ends that have already
been extended by the +2/+4 rule in the final grid; a used row there that is still classified genuine is written
as "reached the +4 end, stopped by the rule", with its measured changes kept in the value columns.
"""
import argparse
import os

import pandas as pd

CLASS_ZH = [
    ("natural (alpha_max, all-zero model)", "自然（α_max，全零模型）", "不扩展"),
    ("natural (two-step change <= 1e-3 SD)", "自然（再走两步的预测变化 ≤1e-3 SD）", "不扩展"),
    ("natural (bounded h2), limit change > 1e-3 SD", "自然（h² 到达 0 或 1 的边界）", "不扩展"),
    ("natural (bounded: delta = 0, h2 = 1, on the grid)", "自然（δ = 0，即 h² = 1）", "不扩展"),
    ("natural (bounded weight)", "自然（权重限于 [0, 1]）", "不扩展"),
    ("natural (limit change <= 1e-3 SD)", "自然（极限处预测变化 ≤1e-3 SD）", "不扩展"),
    ("genuine (two-step change > 1e-3 SD)", "真实（再走两步的预测变化 >1e-3 SD）", "需扩展"),
    ("genuine (limit change > 1e-3 SD)", "真实（极限处预测变化 >1e-3 SD）", "需扩展"),
    ("genuine (extended)", "KRR γ 端点（按 +2/+4 规则处理）", "按 +2/+4 规则"),
    ("gamma end (extension rule)", "KRR γ 端点（按 +2/+4 规则处理）", "按 +2/+4 规则"),
    ("not measured", "未测量", "—"),
]


def zh(c):
    for en, z, act in CLASS_ZH:
        if str(c).startswith(en):
            return z + (str(c)[len(en):] if len(str(c)) > len(en) else ""), act
    return str(c), ""


def normalise(label, grid, path, plus4=()):
    d = pd.read_csv(path)
    if "scale" in d.columns:            # maize kernel
        d = d.assign(split_type="外层折与部署", family=d.family + " (" + d.scale + ")")
    if "kind" in d.columns:             # maize leaf
        d = d.assign(family=d.family)
    if "used" not in d.columns:
        d["used"] = True
    out = pd.DataFrame(dict(
        数据集=label, 最终网格=grid,
        层级=d.split_type.map({"final": "最终拟合（部署）", "outer": "外层折"}).fillna(d.split_type),
        模型族=d.family, 超参数=d.parameter, 端点=d.end.map({"lower": "下端", "upper": "上端"}),
        被所选模型使用=d.used.map({True: "是", False: "否"}), 次数=d.n,
        极限处最大变化_SD=d.max_change_sd, 乘权重后最大变化_SD=d.max_weighted_change_sd,
        再走两步最大变化_SD=d.max_two_step_change_sd))
    for col, name in (("min_two_step_change_sd", "再走两步最小变化_SD"),
                      ("min_two_step_change_alpha_scaled_sd", "再走两步最小变化_α随γ缩放_SD"),
                      ("max_two_step_change_alpha_scaled_sd", "再走两步最大变化_α随γ缩放_SD")):
        if col in d.columns:
            out[name] = d[col].values
    cz = [zh(c) for c in d.classification]
    cls, act = [c[0] for c in cz], [c[1] for c in cz]
    for i, (fam, par, end, used, c) in enumerate(zip(d.family, d.parameter, d.end, d.used, d.classification)):
        if bool(used) and str(c).startswith("genuine") and any(
                str(fam).startswith(f) and str(par) == p and (e is None or str(end) == e) for f, p, e in plus4):
            cls[i] = "到达 +4 端，按规则停止（仍贴边；实测变化见数值列）"
            act[i] = "按规则停止（+4 端）"
    out.insert(7, "分类", cls)
    out["处理"] = act
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--plus4", nargs="*", default=[], help="LABEL:FAMILY:PARAMETER[:END] ...")
    a = ap.parse_args()
    p4 = {}
    for spec in a.plus4:
        f = spec.split(":")
        p4.setdefault(f[0], []).append((f[1], f[2], f[3] if len(f) > 3 else None))
    parts = []
    for spec in a.inputs:
        label, grid, path = spec.split("=", 2)
        parts.append(normalise(label, grid, path, p4.get(label, ())))
    df = pd.concat(parts, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.dest)), exist_ok=True)
    df.to_csv(a.dest, index=False, encoding="utf-8-sig")
    print(len(df))


if __name__ == "__main__":
    main()
