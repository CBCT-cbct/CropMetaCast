"""leaf_grid_run.py -- maize leaf production models (panel metabolites and sugar ratios: T ridge,
GBLUP and RKHS on the extended genotyped panel, NNLS stack) with a named grid configuration.

The frozen leaf pipeline (run_leaf.py and its modules, unchanged) reads its hyperparameter grids from
module constants of four modules; this wrapper sets them before the pipeline runs:

  "v1.0"  the v1.0 release grids: T ridge alpha {1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 10};
          G alpha 10^[-7, 3] (41 steps of 0.25); RKHS bandwidth h {0.25, 0.5, 1, 2, 4}.
  "v1.1"  each end extended by two steps: T alpha + {1e-6, 1e-5} and {100, 1000};
          G alpha + 10^-7.5, 10^-7.25 and 10^3.25, 10^3.5; h + {0.0625, 0.125} and {8, 16}.
  "v1.2a" second round (genuine lower ends of the v1.1 run: T alpha, GE5 bandwidth): v1.1 with two more
          steps at these ends, T alpha + {1e-8, 1e-7}, h + {0.015625, 0.03125}.
  "v1.2b" two further steps: T alpha + {1e-10, 1e-9}, h + {0.00390625, 0.0078125}.

Usage (inside the analysis container, with the pipeline tree bound at its expected location):
  python leaf_grid_run.py --grid v1.1 {preflight,deployment,nested}
Writes OUT_ROOT/grid_config.json next to the pipeline outputs.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_leaf as RL  # noqa: E402  (imports the frozen modules)

EXTENSIONS = {
    "v1.0": None,
    "v1.1": dict(t_low=[1e-6, 1e-5], t_high=[100.0, 1000.0],
                 g_low=[10.0 ** -7.5, 10.0 ** -7.25], g_high=[10.0 ** 3.25, 10.0 ** 3.5],
                 h_low=[0.0625, 0.125], h_high=[8.0, 16.0]),
    "v1.2a": dict(t_low=[1e-8, 1e-7, 1e-6, 1e-5], t_high=[100.0, 1000.0],
                  g_low=[10.0 ** -7.5, 10.0 ** -7.25], g_high=[10.0 ** 3.25, 10.0 ** 3.5],
                  h_low=[0.015625, 0.03125, 0.0625, 0.125], h_high=[8.0, 16.0]),
    "v1.2b": dict(t_low=[1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5], t_high=[100.0, 1000.0],
                  g_low=[10.0 ** -7.5, 10.0 ** -7.25], g_high=[10.0 ** 3.25, 10.0 ** 3.5],
                  h_low=[0.00390625, 0.0078125, 0.015625, 0.03125, 0.0625, 0.125], h_high=[8.0, 16.0]),
}
MODULES = ("panel_fit", "panel", "ratio", "ratio_fit")


def apply_grid(name):
    ext = EXTENSIONS[name]
    record = {}
    for m in MODULES:
        mod = getattr(RL, m)
        if ext is not None:
            mod.ALPHAS_T = list(ext["t_low"]) + list(mod.ALPHAS_T) + list(ext["t_high"])
            mod.ALPHAS_G = list(ext["g_low"]) + list(mod.ALPHAS_G) + list(ext["g_high"])
            h = list(ext["h_low"]) + list(mod.H_GRID) + list(ext["h_high"])
            mod.H_GRID = tuple(h) if isinstance(mod.H_GRID, tuple) else h
        assert list(mod.ALPHAS_T) == sorted(mod.ALPHAS_T) and list(mod.ALPHAS_G) == sorted(mod.ALPHAS_G)
        record[mod.__name__] = dict(alphas_t=[float(a) for a in mod.ALPHAS_T], alphas_g=[float(a) for a in mod.ALPHAS_G],
                                    h_grid=[float(h) for h in mod.H_GRID])
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="v1.1", choices=sorted(EXTENSIONS))
    ap.add_argument("phase", choices=["preflight", "deployment", "nested"])
    a = ap.parse_args()
    record = apply_grid(a.grid)
    RL.root.mkdir(parents=True, exist_ok=True)
    with open(RL.root / "grid_config.json", "w", encoding="utf-8") as f:
        json.dump(dict(grid=a.grid, modules=record), f, indent=1)
    sys.argv = [sys.argv[0], a.phase]
    RL.main()


if __name__ == "__main__":
    main()
