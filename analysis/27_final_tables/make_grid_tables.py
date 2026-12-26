"""make_grid_tables.py -- the final hyperparameter grid of every dataset (one table, single release label)
and the grid-change rows of 变更清单.csv (internal names v1.0 / v1.1 / v1.2a / v1.2b).

Usage: python work/make_grid_tables.py --decisions DECISIONS.json --dest-dir DIR
DECISIONS.json maps dataset -> final internal grid name (e.g. {"Rice210": "v1.2b", ...}).
Writes DIR/最终网格表.csv and DIR/grid_changes_for_change_list.csv.
"""
import argparse
import json
import os

import pandas as pd

REML_RICE = {"v1.0": "log10 δ ∈ [−3, 3]，步长 0.05（121 点）", "v1.1": "log10 δ ∈ [−3.1, 3.1]（两端各 +2 步，125 点）",
             "v1.3a": "log10 δ ∈ [−3.2, 3.1]（下端在 v1.1 上再扩 2 步，127 点）", "v1.3b": "log10 δ ∈ [−3.3, 3.1]（下端在 v1.1 上再扩 4 步，129 点）"}
RIDGE_RICE = {"v1.0": "log10 frac ∈ [−11, 7]，步长 0.25（73 点）", "v1.1": "log10 frac ∈ [−11.5, 7.5]（两端各 +2 步，77 点）"}
ENET = {"v1.0": "6 个对数等距 α：α_max … 1e-3·α_max", "v1.1": "同 v1.0 再加 2 个更小的点（每步 ×10^−0.6，共 8 点）；α_max 为全零模型（自然上界）",
        "v1.3a": "同 v1.0 再加 4 个更小的点（每步 ×10^−0.6，共 10 点）", "v1.3b": "同 v1.0 再加 6 个更小的点（共 12 点）"}
KRR_G = {"v1.0": "γ 倍数 {0.5, 1, 2}（γ = 倍数/p）", "v1.1": "γ 倍数 2^[−3, 3]（7 点）",
         "v1.2a": "γ 倍数 2^[−5, 5]（11 点）", "v1.2b": "γ 倍数 2^[−7, 7]（15 点）"}
KRR_A_RICE = {"v1.0": "α {0.01 … 100}（5 点）", "v1.1": "α 10^[−4, 4]（9 点）",
              "v1.2a": "α 10^[−6, 4]（11 点）", "v1.2b": "α 10^[−8, 4]（13 点）"}
KRR_A_CANOLA = {"v1.0": "α {0.01 … 100}（5 点）", "v1.1": "α 10^[−4, 4]（9 点）"}
REML_CANOLA = {"v1.0": "δ ∈ {0} ∪ 10^[−4, 4]，步长 0.05（162 点）", "v1.1": "δ ∈ {0} ∪ 10^[−4, 4.1]（上端 +2 步，164 点；δ = 0 即 h² = 1 为自然下界）"}
RIDGE_CANOLA = {"v1.0": "log10 frac ∈ [−3, 3]，步长 0.15（41 点）", "v1.1": "log10 frac ∈ [−3.3, 3.3]（两端各 +2 步，45 点）",
                "v1.2": "log10 frac ∈ [−7.2, 3.3]（下端延伸到无岭极限，变化 ≤1e-3 SD；71 点）"}
W_WK = "w ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1}（有界，不扩展）"
W_BLEND = "w ∈ {0, 0.25, 0.5, 0.75, 1}（有界，不扩展）"
K_ALPHA = {"v1.0": "log10 α ∈ [−7, 3]，步长 0.25（41 点）", "v1.1": "log10 α ∈ [−7.5, 3.5]（两端各 +2 步，45 点）"}
K_H = {"v1.0": "h ∈ {0.25, 0.5, 1, 2, 4}", "v1.1": "h ∈ 2^[−4, 4]（9 点）", "v1.2a": "h ∈ 2^[−6, 6]（13 点）", "v1.2b": "h ∈ 2^[−8, 8]（17 点）"}
L_T = {"v1.0": "α_T ∈ {1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 10}", "v1.1": "α_T 加 {1e-6, 1e-5} 与 {100, 1000}（13 点）",
       "v1.2a": "α_T 下端再加 {1e-8, 1e-7}（15 点）", "v1.2b": "α_T 下端再加 {1e-10, 1e-9, 1e-8, 1e-7}（17 点）"}
L_G = {"v1.0": "log10 α_G ∈ [−7, 3]，步长 0.25（41 点）", "v1.1": "log10 α_G ∈ [−7.5, 3.5]（45 点）"}
L_H = {"v1.0": "h_G5 ∈ {0.25, 0.5, 1, 2, 4}", "v1.1": "h_G5 ∈ 2^[−4, 4]（9 点）",
       "v1.2a": "h_G5 ∈ 2^[−6, 4]（下端再扩 2 步，11 点）", "v1.2b": "h_G5 ∈ 2^[−8, 4]（下端再扩 4 步，13 点）"}
KRR_OF = {"v1.3a": "v1.2b", "v1.3b": "v1.2b"}   # the v1.3 configurations keep the v1.2b KRR grids


def rows_for(ds, final):
    """(family, parameter, v1.0 grid, final grid, internal-name chain, rule note) for one dataset."""
    out = []
    if ds in ("Rice210", "HZAU_leaf", "HZAU_grain"):
        has_t = ds == "Rice210"
        if final in ("v1.3a", "v1.3b"):
            out.append(("LIN-G", "REML δ", REML_RICE["v1.0"], REML_RICE[final], f"v1.0 → v1.1 → {final}",
                        "下端：v1.2 的 WK 选择有 149 次落在 −3.1 端，极限变化最大 0.0067 SD（>1e-3，审计 A 部分）→ 按 +2/+4 规则扩到 −3.3；"
                        "到 +4 端仍有 149 次，按规则停止（见最终边界表）；上端 h²≈0.0008 为有界边界，不再扩展"))
        else:
            out.append(("LIN-G", "REML δ", REML_RICE["v1.0"], REML_RICE["v1.1"], "v1.0 → v1.1", "上端 h²≈0.0008 为有界边界，不再扩展"))
        if has_t:
            out.append(("LIN-T", "岭比例 frac", RIDGE_RICE["v1.0"], RIDGE_RICE["v1.1"], "v1.0 → v1.1", "两端在最终网格下的极限变化 ≤1e-3 SD（自然）"))
            out.append(("WK", "权重 w / REML δ", W_WK, W_WK + "；δ 同 LIN-G", "v1.0 → v1.1" + (f" → {final}" if final in ("v1.3a", "v1.3b") else ""),
                        "w 有界；δ 见 LIN-G 一行" if final in ("v1.3a", "v1.3b") else "w 有界；δ 下端 h²≈1 为有界边界"))
            out.append(("BLEND", "权重 w", W_BLEND, W_BLEND, "v1.0", "有界"))
        out.append(("ENET", "α", ENET["v1.0"], ENET["v1.1"], "v1.0 → v1.1", "下端在最终网格下按两步外推判断"))
        kg = KRR_OF.get(final, final)
        g = kg if kg in KRR_G else "v1.1"
        out.append(("KRR", "γ 倍数", KRR_G["v1.0"], KRR_G[g], f"v1.0 → v1.1 → {g}", "真实边界：+2 步；若有生产选择在 +2 端则用 +4（本数据集按规则取 " + g + "）；到 +4 端仍贴边的按规则停止（见最终边界表）"))
        out.append(("KRR", "α", KRR_A_RICE["v1.0"], KRR_A_RICE[g], f"v1.0 → v1.1 → {g}",
                    "第一轮下端极限变化 >1e-3 SD → 外扩；第二轮随 γ 再扩到 1e-8，审计 A 部分指出按规则 1e-6 处已是自然边界、这次外扩并非必要"
                    "（Rice210 有 19 个最终 KRR 包的 α 因此改变，对预测影响 ≤1.5e-5 SD）；决定不回退，方法里写明" if g == "v1.2b" else "下端极限变化 >1e-3 SD 的拟合存在 → 外扩"))
    elif ds in ("RIPR_leaf", "IPK"):
        out.append(("LIN-G", "REML δ", REML_CANOLA["v1.0"], REML_CANOLA["v1.1"], "v1.0 → v1.1", "上端 h²≈0 有界"))
        out.append(("LIN-T", "岭比例 frac", RIDGE_CANOLA["v1.0"], RIDGE_CANOLA["v1.2"], f"v1.0 → v1.1 → {final}", "下端为真实边界，延伸到无岭极限（≤1e-3 SD）；上端自然"))
        out.append(("WK", "权重 w / REML δ", W_WK, W_WK + "；δ 同 LIN-G", "v1.0 → v1.1", "有界"))
        out.append(("BLEND", "权重 w", W_BLEND, W_BLEND, "v1.0", "有界"))
        if ds == "IPK" and final in ("v1.3a", "v1.3b"):
            out.append(("ENET", "α", ENET["v1.0"], ENET[final], f"v1.0 → v1.1 → {final}",
                        "下端：v1.2b 有 1 个外层折在最小 α 端（真实边界，审计 A 部分）→ 按 +2/+4 规则扩展；v1.3a 端没有生产选择，取 v1.3a"
                        "（与 v1.3b 的 2,464 个选择完全相同）；上端 α_max 自然"))
        else:
            out.append(("ENET", "α", ENET["v1.0"], ENET["v1.1"], "v1.0 → v1.1", "上端 α_max 自然"))
        if ds == "IPK":
            kg = KRR_OF.get(final, final)
            g = kg if kg in KRR_G else "v1.1"
            out.append(("KRR", "γ 倍数", KRR_G["v1.0"], KRR_G[g], f"v1.0 → v1.1 → {g}", "真实边界：+2/+4 规则，本数据集取 " + g + "；到 +4 端仍贴边的按规则停止（见最终边界表）"))
            out.append(("KRR", "α", KRR_A_CANOLA["v1.0"], KRR_A_CANOLA["v1.1"], "v1.0 → v1.1", "下端极限变化 ≤1e-3 SD（自然）"))
    elif ds == "maize_kernel":
        g = final if final in K_H else "v1.1"
        out.append(("GBLUP / RKHS", "α", K_ALPHA["v1.0"], K_ALPHA["v1.1"], "v1.0 → v1.1", "两端极限变化 ≤1e-3 SD（自然）"))
        out.append(("RKHS", "带宽 h", K_H["v1.0"], K_H[g], f"v1.0 → v1.1 → {g}", "两端为真实边界：+2/+4 规则，本数据集取 " + g + "；到 +4 端仍贴边的按规则停止（见最终边界表）"))
        out.append(("脂肪酸 2 个模型（A3、A4）", "α / h", "v1.0 网格", "v1.0 网格（冻结协议）", "v1.0", "步骤 2 冻结协议；所选值都在网格内部"))
    elif ds == "maize_leaf":
        chain = "v1.0 → v1.1" + (" → v1.2a" if final in ("v1.2a", "v1.2b") else "") + (" → v1.2b" if final == "v1.2b" else "")
        out.append(("T 岭", "α_T", L_T["v1.0"], L_T.get(final, L_T["v1.1"]), chain,
                    "v1.1 下端为真实边界 → 按 +2/+4 规则外扩；最终网格下端极限变化 ≤1e-3 SD（自然）" if final in ("v1.2a", "v1.2b") else ""))
        out.append(("GE4 / GE5", "α_G", L_G["v1.0"], L_G["v1.1"], "v1.0 → v1.1", "两端自然"))
        out.append(("GE5", "h_G5", L_H["v1.0"], L_H.get(final, L_H["v1.1"]), chain,
                    "下端为真实边界：+2/+4 规则，到 +4 端仍贴边的按规则停止；从 v1.0 算起下端共扩 6 步" if final == "v1.2b" else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--dest-dir", required=True)
    a = ap.parse_args()
    dec = json.load(open(a.decisions, encoding="utf-8"))
    rows = []
    for ds, final in dec.items():
        for fam, par, g0, gf, chain, note in rows_for(ds, final["grid"]):
            rows.append(dict(dataset=ds, family=fam, parameter=par, grid_v1_0=g0, grid_final=gf, internal_names=chain,
                             rule=note if not final.get("notes", {}).get(fam) else final["notes"][fam]))
    df = pd.DataFrame(rows)
    os.makedirs(a.dest_dir, exist_ok=True)
    df.to_csv(os.path.join(a.dest_dir, "grid_changes_for_change_list.csv"), index=False, encoding="utf-8")
    df.rename(columns={"dataset": "数据集", "family": "模型族", "parameter": "超参数", "grid_v1_0": "发布网格（v1.0）",
                       "grid_final": "最终网格", "internal_names": "内部名称", "rule": "依据"}).to_csv(
        os.path.join(a.dest_dir, "最终网格表.csv"), index=False, encoding="utf-8-sig")
    print(len(df))


if __name__ == "__main__":
    main()
