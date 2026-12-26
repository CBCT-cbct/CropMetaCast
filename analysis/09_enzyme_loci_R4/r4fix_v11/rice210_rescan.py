# R4 fix (2026-12-08): rerun the Rice210 in-fold EMMAX bin scan with the ORIGINAL r34 code (process_G only) to recover per-fold hits
# with bin indices (the stored I3 locus table kept only approximate positions). Reads /r34hz (read-only); writes /work/out/r4fix/rice210_scan.
import os, sys, json, time
import numpy as np
os.environ["R34_NPROC"] = "2"
sys.argv = ["r34_rice210_scan.py", "/r34hz"]
import importlib.util
spec = importlib.util.spec_from_file_location("r34scan", "/r34hz/r34_rice210_scan.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
b = np.load("/r34hz/rice210_bundle.npz", allow_pickle=True)
G = b["G"].astype(np.float64); Y = b["Y"].astype(np.float64)
targets_idx = b["targets_idx"]; folds = json.loads(b["folds_json"].item()); marker_names = b["marker_names"]
out = "/work/out/r4fix/rice210_scan"; os.makedirs(out, exist_ok=True)
t0 = time.time(); m.process_G(G, Y, targets_idx, folds, out, marker_names)
print("rescan done", round(time.time() - t0), "s", flush=True)
