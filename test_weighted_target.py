"""Test: how the metrics change when the annotator mean (the target t) weights each
annotator by how many training masks they contributed, instead of equally.

    t_w = sum_a w_a m_a / sum_a w_a,  w_a = number of basePart training masks of
    annotator a (per organ), over the annotators present for the test patient.

The methods' predictions are unchanged; only the reference moves. Scored as in
evaluate_all.py: Dice (mean >= 0.5 vs target >= 0.5), Soft Dice, ECE / ACE
(10 bins), and on the Bernoulli variance maps (MCD: aleatoric part) over the
whole volume CoS, J_w and TUR (pooled over patients).

Run from scripts/:  python test_weighted_target.py
Writes results_arrhenius/weighted_target_test.csv.
"""
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

import dataloader_crop
from dataloaderV2 import build_dataset_dicts
from method_io import METHODS, ORGANS, case_patient_id, load_method_case, root_dir
from plot_utils import SLOT_TITLES

R = os.environ.get("LUNDPROBE_ROOT", root_dir)
PATIENTS = ["newAcq_250d6075dd465a1a", "newAcq_433a8d44fddd5b7f", "newAcq_4a136e8fe320bd13",
            "newAcq_a2d24552f65c899e", "newAcq_e8b9b3930e9aa8f4"]
EVAL = ["baseline", "mcd", "tta", "condunet", "probunet", "phiseg", "flowssn"]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def annotator(path, organ):
    return re.search(rf"mask_{organ}_(.+?)\.nii", os.path.basename(path)).group(1)


# Training masks per annotator and organ (one basePart entry per patient and annotator).
train = build_dataset_dicts(R, dataset_type="basePart")["train"]
counts = {o: Counter(annotator(e[o], o) for e in train) for o in ORGANS}
for o in ORGANS:
    tot = sum(counts[o].values())
    print(f"\n{o} training masks per annotator ({tot}):")
    for a, n in sorted(counts[o].items()):
        print(f"  {a:12s} {n:4d}  ({n / tot:.1%})")


def calib(p, t, n_bins=10):
    p, t = p.reshape(-1), t.reshape(-1)
    edges = torch.linspace(0, 1, n_bins + 1, device=p.device)
    ece, errs = 0.0, []
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1]))
        if m.any():
            e = (t[m].mean() - p[m].mean()).abs()
            ece += m.sum() / p.numel() * e
            errs.append(e)
    return float(ece), float(torch.stack(errs).mean())


def scores(P, U, t):
    """P mean prediction, U predicted variance map, t target (all on dev)."""
    T = t * (1 - t)
    ece, ace = calib(P, t)
    Pd, Ud, Td = P.double(), U.double(), T.double()
    return {"Dice": float(2 * ((P >= .5) & (t >= .5)).sum() / ((P >= .5).sum() + (t >= .5).sum())),
            "Soft Dice": float(2 * torch.minimum(Pd, t.double()).sum() / (Pd.sum() + t.double().sum())),
            "ECE x1e3": ece * 1e3, "ACE": ace,
            "CoS": float((Ud * Td).sum() / torch.sqrt((Ud ** 2).sum() * (Td ** 2).sum())),
            "J_w": float(torch.minimum(Ud, Td).sum() / torch.maximum(Ud, Td).sum()),
            "upred": float(Ud.sum()), "uobs": float(Td.sum())}


ds = dataloader_crop.get_dataloaders(root_dir=R, batch_size=1, num_workers=0,
                                     dataset_type="extendedPart").dataset
rows = []
for idx, entry in enumerate(ds.data):
    pid = case_patient_id(entry)
    if pid not in PATIENTS:
        continue
    item = ds[idx]
    case = f"case_{idx}_b0"
    targets = {}
    for o in ORGANS:
        masks = item[o][:, 0].to(dev).float()                       # (N, H, W, D)
        w = torch.tensor([counts[o][annotator(p, o)] for p in entry[o]], device=dev, dtype=torch.float32)
        targets[o] = {"equal": masks.mean(0),
                      "weighted": (w[:, None, None, None] * masks).sum(0) / w.sum()}
    for m in EVAL:
        s = load_method_case(METHODS[m], case, pid)
        if s is None:
            continue
        for o in ORGANS:
            x = torch.from_numpy(s[o]).to(dev)
            P = x.mean(0)
            U = (x * (1 - x)).mean(0) if m == "mcd" else P * (1 - P)   # MCD: aleatoric part
            del x
            for kind, t in targets[o].items():
                rows.append({"patient": pid, "method": SLOT_TITLES.get(m, m), "organ": o,
                             "target": kind, **scores(P, U, t)})
    print("done", pid)

df = pd.DataFrame(rows)
agg = df.groupby(["organ", "method", "target"], sort=False).agg(
    {k: "mean" for k in ["Dice", "Soft Dice", "ECE x1e3", "ACE", "CoS", "J_w"]} | {"upred": "sum", "uobs": "sum"})
agg["TUR"] = agg.pop("upred") / agg.pop("uobs")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_arrhenius", "weighted_target_test.csv")
agg.round(4).to_csv(out)
pd.set_option("display.width", 200)
for o in ORGANS:
    a = agg.loc[o]
    wide = a.xs("equal", level="target").round(3).astype(str) + " -> " + a.xs("weighted", level="target").round(3).astype(str)
    print(f"\n== {o}: equal -> weighted target")
    print(wide.to_string())
# How far the targets themselves move
print("\nSaved", out)
